#!/usr/bin/env python3
"""Phase 3 - train the progression model (latent neural ODE + drug PK/PD) with patient-level validation and test.

    python scripts/phase3_train.py --work outputs

Needs features_volumes.csv and feature_maps.npz from Phase 2. Writes twin_model.pt, CV / test tables and figures.
"""
import copy
import json
import math
import time

from _common import ot, parser, setup

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import wilcoxon
from sklearn.model_selection import GroupKFold


DEV = "cuda" if torch.cuda.is_available() else "cpu"
ZDIM, EPOCHS, LR, ENSEMBLE = 32, 300, 2e-3, 5
DT = 2.0                  # ODE step (weeks) during training
LAMBDA_R = 1.0            # penalty on the residual drift r (keeps 'untreated' = return to untreated state)
L2_DELTA = 0.01           # L2 penalty on the linear drug-effect weights (chosen by dev CV, not on test)
RIDGE_ALPHA = 1000.0      # statistical comparator: ridge regression of the change from baseline (chosen by dev CV)

def centre_idx(shape):
    gh, gw = shape
    yy, xx = np.meshgrid((np.arange(gh) - (gh - 1) / 2) * ot.CFG["SCAN_SPAN_MM"] / gh,
                         (np.arange(gw) - (gw - 1) / 2) * ot.CFG["LATERAL_MM"] / gw, indexing="ij")
    return np.sqrt(yy ** 2 + xx ** 2) < 0.5

def make_batch(batch_eyes, Zall, rng, from_first=False, inj_override=None):
    """Random start visit per eye; targets = all later visits. z_ss = each eye's baseline (untreated) state."""
    B = len(batch_eyes)
    starts = [0 if from_first else int(rng.integers(0, len(e["t"]) - 1)) for e in batch_eyes]
    t0 = np.array([e["t"][s] for e, s in zip(batch_eyes, starts)], np.float32)
    horizon = int(np.ceil(max(e["t"][-1] - e["t"][s] for e, s in zip(batch_eyes, starts)) / DT)) + 1
    injs = inj_override or [e["inj"] for e in batch_eyes]
    K = max(len(x) for x in injs)
    inj = np.full((B, K), np.nan, np.float32)
    for i, x in enumerate(injs): inj[i, :len(x)] = np.asarray(x) + 1e-3      # injection given right after the scan
    z0 = np.stack([Zall[e["idx"][s]] for e, s in zip(batch_eyes, starts)])
    zss = np.stack([Zall[e["idx"][0]] for e in batch_eyes])
    tgt = []
    for i, (e, s) in enumerate(zip(batch_eyes, starts)):
        for j in range(s + 1, len(e["t"])):
            tgt.append((i, int(round((e["t"][j] - e["t"][s]) / DT)), e["idx"][j], e["bcva"][j]))
    S = np.stack([e["s"] for e in batch_eyes])
    return z0, zss, t0, inj, S, horizon, tgt

def to_dev(*xs):
    return [torch.tensor(x, device=DEV) for x in xs]

def train_twin(train_eyes, Zall, codec, seed=0, epochs=None, verbose=False):
    epochs = epochs or EPOCHS
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = ot.TwinODE(ZDIM, ot.N_STATIC).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    V = torch.tensor(codec.V * codec.zs[:, None], dtype=torch.float32, device=DEV)    # latent -> standardized map
    Zt = torch.tensor(Zall, dtype=torch.float32, device=DEV)
    bs = min(16, len(train_eyes))
    for ep in range(epochs):
        perm = rng.permutation(len(train_eyes)); tot = 0
        for b in range(0, len(perm), bs):
            be = [train_eyes[i] for i in perm[b:b + bs]]
            z0, zss, t0, inj, S, Hh, tgt = make_batch(be, Zall, rng)
            if not tgt: continue
            z0, zss, t0, inj, S = to_dev(z0, zss, t0, inj, S)
            traj = model.rollout(z0, S, t0, Hh, inj, dt=DT, z_ss=zss)               # (B, Hh+1, Z)
            bi = torch.tensor([x[0] for x in tgt], device=DEV); ti = torch.tensor([x[1] for x in tgt], device=DEV)
            zi = torch.tensor([x[2] for x in tgt], device=DEV)
            zp, zt = traj[bi, ti], Zt[zi]
            loss = ((zp - zt) @ V).pow(2).mean() + (zp - zt).pow(2).mean()
            bc = torch.tensor([x[3] for x in tgt], dtype=torch.float32, device=DEV)
            ok = torch.isfinite(bc)
            if ok.any():
                loss = loss + 0.1 * (model.bcva(zp[ok], S[bi[ok]]) - (bc[ok] - 65) / 15).pow(2).mean()
            loss = loss + L2_DELTA * sum(p.pow(2).sum() for n_, p in model.delta.named_parameters() if n_.endswith("weight"))
            sub = traj[:, ::4]
            r = model.scale_f * model.f(torch.cat([sub.reshape(-1, ZDIM), S.repeat_interleave(sub.shape[1], 0)], -1))
            loss = loss + LAMBDA_R * (r @ V).pow(2).mean() * 100
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tot += loss.item()
        sched.step()
        if verbose and ep % 50 == 0:
            print(f"ep {ep:4d} loss {tot:.4f}  tau={math.exp(model.log_tau.item()):.2f} wk  "
                  f"EC50={math.exp(model.log_ec50.item()):.2f}  median 1/k={float((1 / model.k).median()):.1f} wk")
    return model.eval()

def forecast(models, e, Zall, codec, inj_override=None):
    """Forecast every later visit from the baseline scan. Returns (T-1, C, gh, gw) maps (ensemble mean)."""
    z0, zss, t0, inj, S, Hh, tgt = make_batch([e], Zall, None, from_first=True,
                                              inj_override=[inj_override] if inj_override is not None else None)
    z0, zss, t0, inj, S = to_dev(z0, zss, t0, inj, S)
    outs = []
    with torch.no_grad():
        for m in models:
            traj = m.rollout(z0, S, t0, Hh, inj, dt=DT, z_ss=zss)[0].cpu().numpy()
            outs.append(np.maximum(codec.decode(traj[[x[1] for x in tgt]]), 0))
    return np.mean(outs, 0)

RIDGE_TAUS = (3.0, 10.0, 30.0)
def ridge_design(e, Zall, t):
    """Comparator: change from baseline = sum_b (1 - exp(-t/tau_b)) * W_b [z_baseline, s, 1] (no dosing input)."""
    x = np.concatenate([Zall[e["idx"][0]], e["s"], [1.0]])
    ph = np.stack([1 - np.exp(-np.asarray(t, float) / tb) for tb in RIDGE_TAUS], -1)
    return (ph[:, :, None] * x[None, None, :]).reshape(len(t), -1)

def ridge_fit(tr_eyes, Zall, alpha=RIDGE_ALPHA):
    X = np.concatenate([ridge_design(e, Zall, e["t"][1:] - e["t"][0]) for e in tr_eyes])
    Y = np.concatenate([Zall[e["idx"][1:]] - Zall[e["idx"][0]] for e in tr_eyes])
    sx = X.std(0) + 1e-6
    return np.linalg.solve((X / sx).T @ (X / sx) + alpha * np.eye(X.shape[1]), (X / sx).T @ Y), sx

def ridge_forecast(Wsx, e, Zall, codec):
    W, sx = Wsx
    dz = (ridge_design(e, Zall, e["t"][1:] - e["t"][0]) / sx) @ W
    return np.maximum(codec.decode(Zall[e["idx"][0]][None] + dz), 0)

def cst_from_map(m):            # m (..., C, gh, gw) -> central total thickness (sum of 7 layers)
    return m[..., :7, :, :].sum(-3)[..., CENTRE].mean(-1)
def fluid_from_map(m):
    return (m[..., 7, :, :] + m[..., 8, :, :]).mean((-1, -2))

def eye_stats(D, ref="twin", n_boot=5000, seed=0):
    E = D.groupby(["eye", "pid", "method"])[["cst_err", "fluid_err"]].mean().unstack("method")
    P = E.groupby(level="pid").mean(); pids_ = P.index.values; rng = np.random.default_rng(seed)
    boot = [rng.choice(pids_, len(pids_)) for _ in range(n_boot)]
    rows = []
    for m in E["cst_err"].columns:
        row = dict(method=m, eyes=len(E))
        for k in ("cst_err", "fluid_err"):
            bs = [P[k][m].loc[b].mean() for b in boot]
            row[k] = E[k][m].mean(); row[k + "_ci"] = f"[{np.percentile(bs, 2.5):.1f}, {np.percentile(bs, 97.5):.1f}]"
        if m != ref:
            row["ref_better_eyes"] = f"{int((E['cst_err'][ref] < E['cst_err'][m]).sum())}/{len(E)}"
            row["wilcoxon_p_cst"] = wilcoxon(E["cst_err"][ref], E["cst_err"][m]).pvalue
            row["wilcoxon_p_fluid"] = wilcoxon(E["fluid_err"][ref], E["fluid_err"][m]).pvalue
        if "d_cst_pred" in D and D[D.method == m].d_cst_pred.notna().all():
            g = D[D.method == m]
            row["R2_dCST"] = 1 - ((g.d_cst_pred - g.d_cst_true) ** 2).sum() / ((g.d_cst_true - g.d_cst_true.mean()) ** 2).sum()
            row["r_dCST"] = np.corrcoef(g.d_cst_pred, g.d_cst_true)[0, 1]
        rows.append(row)
    return pd.DataFrame(rows).set_index("method").round(4)


def main():
    global EPOCHS, ENSEMBLE, CENTRE
    p = parser(__doc__)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--ensemble", type=int, default=5)
    args = p.parse_args()
    WORK = setup(args)
    EPOCHS, ENSEMBLE = args.epochs, args.ensemble

    F = pd.read_csv(ot.artifact("features_volumes.csv"))
    Z = np.load(ot.artifact("feature_maps.npz"), allow_pickle=True)
    MAPS = Z["maps"].astype(np.float32); assert (Z["volume_id"] == F.volume_id.values).all()
    if "study_eye" in F:        # model only the treated study eyes (fellow eyes: no labels, unknown treatment)
        F = F[F.study_eye.astype(bool)]          # keeps original index -> still aligned with MAPS rows
    print("weeks from:", F.week_source.value_counts().to_dict() if "week_source" in F else "n/a")
    print(F.shape, MAPS.shape)

    CENTRE = centre_idx(MAPS.shape[2:])

    eyes = []
    for e, g in F.groupby("eye_uid"):
        g = g.sort_values("week")
        if len(g) < 2: continue
        idx = g.index.values
        t = g.week.values.astype(np.float32)
        if "injection" in g and g.injection.notna().any():
            inj = t[g.injection.fillna(0).values > 0]
        else:
            inj = t.copy() if ot.CFG["INJECT_AT_EVERY_VISIT"] else np.array([t[0]])
        bcva = g.BCVA.values.astype(np.float32) if "BCVA" in g else np.full(len(g), np.nan, np.float32)
        arm = g.arm.iloc[0] if "arm" in g else None
        eyes.append(dict(eye=e, idx=idx, t=t, inj=inj, bcva=bcva, cohort=g.cohort.iloc[0], arm=arm,
                         s=ot.static_covariates(g.cohort.iloc[0], bcva[0], arm)))
    print(len(eyes), "eyes with >= 2 visits; median visits", np.median([len(e["t"]) for e in eyes]),
          "; max week", max(e["t"].max() for e in eyes))

    TEST_FRAC, SPLIT_SEED = 0.2, 2026
    for e in eyes:
        e["pid"] = e["eye"].split("/")[1][:4]                       # folder 0201GOD -> patient 0201
    pids = sorted({e["pid"] for e in eyes})
    rng_s = np.random.default_rng(SPLIT_SEED)
    arm_of = {p: sorted({e["arm"] for e in eyes if e["pid"] == p})[0] for p in pids}
    TEST_PIDS = []
    for a in sorted(set(arm_of.values())):                           # stratified by trial arm
        ps = [p for p in pids if arm_of[p] == a]
        TEST_PIDS += rng_s.choice(ps, max(1, int(round(TEST_FRAC * len(ps)))), replace=False).tolist()
    test_eyes = [e for e in eyes if e["pid"] in TEST_PIDS]
    dev_eyes = [e for e in eyes if e["pid"] not in TEST_PIDS]
    print(f"TEST: {len(TEST_PIDS)} patients / {len(test_eyes)} eyes | DEV: {len(pids) - len(TEST_PIDS)} patients / {len(dev_eyes)} eyes")
    print("test arms:", pd.Series([e["arm"] for e in test_eyes]).value_counts().to_dict(),
          "| dev arms:", pd.Series([e["arm"] for e in dev_eyes]).value_counts().to_dict())
    assert not ({e["pid"] for e in test_eyes} & {e["pid"] for e in dev_eyes})

    gkf = GroupKFold(5)
    rec = []
    groups = [e["pid"] for e in dev_eyes]
    for fold, (tr, te) in enumerate(gkf.split(np.arange(len(dev_eyes)), groups=groups)):
        tr_eyes, te_eyes = [dev_eyes[i] for i in tr], [dev_eyes[i] for i in te]
        tr_idx = np.concatenate([e["idx"] for e in tr_eyes])
        codec = ot.MapCodec().fit(MAPS[tr_idx], ZDIM)
        Zall = codec.encode(MAPS).astype(np.float32)
        t0_ = time.time()
        models = [train_twin(tr_eyes, Zall, codec, seed=fold)]                   # 1 seed per fold for speed
        rW = ridge_fit(tr_eyes, Zall)
        dm = []
        for e in tr_eyes:
            for j in range(1, len(e["t"])): dm.append((e["t"][j] - e["t"][0], MAPS[e["idx"][j]] - MAPS[e["idx"][0]]))
        for e in te_eyes:
            pred = forecast(models, e, Zall, codec)
            q4w = np.arange(e["t"][0], e["t"][-1] + 4, 4.0)                      # leak test: fixed monthly schedule
            pred_q4 = forecast(models, e, Zall, codec, inj_override=q4w)
            pred_r = ridge_forecast(rW, e, Zall, codec)
            for j in range(1, len(e["t"])):
                truth, base = MAPS[e["idx"][j]], MAPS[e["idx"][0]]
                dt = e["t"][j] - e["t"][0]
                near = [d for w, d in dm if abs(w - dt) <= 4] or [d for w, d in dm]
                cm = base + np.mean(near, 0)
                for name, p in (("twin", pred[j - 1]), ("twin_q4w", pred_q4[j - 1]), ("ridge", pred_r[j - 1]), ("LOCF", base), ("cohort_mean", cm)):
                    rec.append(dict(fold=fold, eye=e["eye"], pid=e["pid"], arm=e["arm"], dt=dt, method=name,
                                    d_cst_pred=cst_from_map(p) - cst_from_map(base), d_cst_true=cst_from_map(truth) - cst_from_map(base),
                                    cst_err=abs(cst_from_map(p) - cst_from_map(truth)),
                                    fluid_err=abs(fluid_from_map(p) - fluid_from_map(truth)),
                                    map_mae=np.abs(p - truth)[:7].mean()))
        print(f"fold {fold}: {len(te_eyes)} test eyes, {(time.time() - t0_) / 60:.1f} min")
    CV = pd.DataFrame(rec)
    CV["horizon"] = pd.cut(CV.dt, [0, 12, 26, 52, 500], labels=["≤12 wk", "12–26 wk", "26–52 wk", ">52 wk"])
    summary = CV.groupby(["horizon", "method"])[["cst_err", "fluid_err", "map_mae"]].mean().unstack("method").round(2)
    summary.columns = [f"{a}|{b}" for a, b in summary.columns]; summary.index = summary.index.astype(str)
    pd.set_option("display.width", 250)
    print(summary[[c for c in summary.columns if c.startswith("cst_err")]])
    print(summary[[c for c in summary.columns if c.startswith("fluid_err")]])
    print(summary[[c for c in summary.columns if c.startswith("map_mae")]])
    print("\nCST error by arm (twin vs LOCF):")
    print(CV[CV.method.isin(["twin", "LOCF"])].groupby(["arm", "method"]).cst_err.mean().unstack().round(1))
    CV.to_csv(WORK / "cv_results.csv", index=False)

    HOLDOUT = sorted([e["eye"] for e in test_eyes], key=lambda x: -len(next(e for e in test_eyes if e["eye"] == x)["t"]))
    fit_eyes = dev_eyes
    print("test eyes (never seen):", HOLDOUT)
    all_idx = np.concatenate([e["idx"] for e in fit_eyes])
    codec = ot.MapCodec().fit(MAPS[all_idx], ZDIM)
    Zall = codec.encode(MAPS).astype(np.float32)
    print("PCA explained variance (first 10):", codec.evr[:10].round(3), " total:", codec.evr.sum().round(3))
    models = [train_twin(fit_eyes, Zall, codec, seed=s, verbose=(s == 0)) for s in range(ENSEMBLE)]
    taus = [math.exp(m.log_tau.item()) for m in models]
    ec50 = [math.exp(m.log_ec50.item()) for m in models]
    resp = [float((1 / m.k).median()) for m in models]
    print("learned drug half-life (weeks):", np.round(taus, 2))
    print("learned EC50:", np.round(ec50, 2), "| median response time 1/k (weeks):", np.round(resp, 1))
    torch.save({"codec": codec.state_dict(), "models": [m.state_dict() for m in models], "model_version": ot.TwinODE.version,
                "model_kwargs": dict(zdim=ZDIM, sdim=ot.N_STATIC, lin_delta=True), "taus": taus, "ec50": ec50, "response_weeks": resp,
                "cv_summary": summary.to_json(), "holdout_eyes": HOLDOUT, "test_patients": TEST_PIDS, "split_seed": SPLIT_SEED, "map_channels": ot.MAP_CHANNELS, "grid": ot.CFG["GRID"]},
               WORK / "twin_model.pt")

    corr_of = lambda m: m - np.maximum(codec.decode(codec.encode(m[None]))[0], 0)
    dm = [(e["t"][j] - e["t"][0], MAPS[e["idx"][j]] - MAPS[e["idx"][0]]) for e in dev_eyes for j in range(1, len(e["t"]))]
    trec = []
    rW = ridge_fit(dev_eyes, Zall)
    for e in test_eyes:
        pred = forecast(models, e, Zall, codec); pred_r = ridge_forecast(rW, e, Zall, codec)
        for j in range(1, len(e["t"])):
            truth, base = MAPS[e["idx"][j]], MAPS[e["idx"][0]]; dt = e["t"][j] - e["t"][0]
            near = [d for w, d in dm if abs(w - dt) <= 4] or [d for w, d in dm]
            for name, pm in (("twin", pred[j - 1]), ("ridge", pred_r[j - 1]), ("LOCF", base), ("cohort_mean", base + np.mean(near, 0))):
                trec.append(dict(task="from_baseline", eye=e["eye"], pid=e["pid"], dt=dt, method=name, cst_err=abs(cst_from_map(pm) - cst_from_map(truth)),
                                 d_cst_pred=cst_from_map(pm) - cst_from_map(base), d_cst_true=cst_from_map(truth) - cst_from_map(base),
                                 fluid_err=abs(fluid_from_map(pm) - fluid_from_map(truth))))
        if len(e["t"]) >= 4:                                         # (b) assimilate visit 3
            tN = e["t"][2] - e["t"][0]; wk = e["t"] - e["t"][0]; inj = e["inj"] - e["t"][0]
            rest, _ = ot.simulate(models, codec, MAPS[e["idx"][2]], e["s"], int(np.ceil(wk[-1] - tN)) + 1,
                                  (inj[inj >= tN - 1e-6] - tN).tolist(), prior_inj=(inj[inj < tN - 1e-6] - tN).tolist(),
                                  device=DEV, maps_ss=MAPS[e["idx"][0]])
            for j in range(3, len(e["t"])):
                truth = MAPS[e["idx"][j]]
                for name, pm in (("twin_assimilated", rest.mean(0)[int(round(wk[j] - tN))] + corr_of(MAPS[e["idx"][2]])),
                                 ("last_seen", MAPS[e["idx"][2]])):
                    trec.append(dict(task="after_visit3", eye=e["eye"], pid=e["pid"], dt=wk[j] - tN, method=name,
                                     cst_err=abs(cst_from_map(pm) - cst_from_map(truth)), fluid_err=abs(fluid_from_map(pm) - fluid_from_map(truth))))
    TEST = pd.DataFrame(trec); TEST.to_csv(WORK / "test_results.csv", index=False)
    TEST_SUMMARY = TEST.groupby(["task", "method"])[["cst_err", "fluid_err"]].mean().round(2)
    print(f"TEST set: {TEST.eye.nunique()} eyes / {len(TEST_PIDS)} patients never used in training or tuning")
    print(TEST_SUMMARY)
    print("\nVALIDATION (patient-grouped CV on development set), all horizons:")
    print(CV.groupby("method")[["cst_err", "fluid_err"]].mean().round(2))

    STATS_CV = eye_stats(CV[CV.method != "twin_q4w"]); print("VALIDATION (dev CV), twin vs others:"); print(STATS_CV)
    STATS_TEST = eye_stats(TEST[TEST.task == "from_baseline"]); print("TEST (forecast from baseline):"); print(STATS_TEST)
    STATS_ASSIM = eye_stats(TEST[TEST.task == "after_visit3"], ref="twin_assimilated"); print("TEST (restart from visit 3):"); print(STATS_ASSIM)
    STATS_CV.to_csv(WORK / "stats_validation.csv"); STATS_TEST.to_csv(WORK / "stats_test.csv"); STATS_ASSIM.to_csv(WORK / "stats_test_assimilated.csv")

    base_idx = np.array([e["idx"][0] for e in fit_eyes])
    z_b = torch.tensor(Zall[base_idx].mean(0, keepdims=True), device=DEV)
    S_ = torch.tensor(np.stack([e["s"] for e in fit_eyes]).mean(0, keepdims=True), dtype=torch.float32, device=DEV)
    with torch.no_grad():
        dl = np.mean([m.full_drug_shift(z_b, S_).cpu().numpy() for m in models], 0)
        un52 = np.mean([m.rollout(z_b, S_, torch.zeros(1, device=DEV), 52, torch.full((1, 1), float("nan"), device=DEV),
                                  treated=False)[:, -1].cpu().numpy() for m in models], 0)
    base_map = codec.decode(z_b.cpu().numpy())
    drug_map = codec.decode(z_b.cpu().numpy() + dl) - base_map
    nat_map = codec.decode(un52) - base_map
    fig, ax = plt.subplots(2, 9, figsize=(24, 5.5))
    for c, name in enumerate(ot.MAP_CHANNELS):
        v = np.abs(drug_map[0, c]).max() + 1e-6
        ax[0, c].imshow(drug_map[0, c], cmap="RdBu_r", vmin=-v, vmax=v); ax[0, c].set_title(f"{name}\nfull drug {drug_map[0, c][CENTRE].mean():+.1f} µm", fontsize=8)
        ax[1, c].imshow(nat_map[0, c], cmap="RdBu_r", vmin=-v, vmax=v); ax[1, c].set_title(f"52 wk untreated {nat_map[0, c][CENTRE].mean():+.1f} µm", fontsize=8)
    for a in ax.ravel(): a.axis("off")
    plt.suptitle("Learned drug effect per layer (top) vs untreated drift over 52 weeks (bottom); centre 1 mm values in titles")
    plt.tight_layout(); plt.savefig(WORK / "learned_effects.png", dpi=110); plt.close("all")
    effects = {n: dict(full_drug_shift_um_centre=float(drug_map[0, c][CENTRE].mean()),
                       untreated_52wk_change_um_centre=float(nat_map[0, c][CENTRE].mean())) for c, n in enumerate(ot.MAP_CHANNELS)}
    json.dump({"effects": effects, "tau_weeks": taus, "ec50": ec50, "response_weeks": resp,
               "validation_cv": json.loads(summary.to_json()), "test_patients": TEST_PIDS,
               "test": {f"{a}|{b}": v for (a, b), v in TEST_SUMMARY.to_dict("index").items()}},
              open(WORK / "twin_summary.json", "w"), indent=2)

    H = [next(e for e in test_eyes if e["eye"] == x) for x in HOLDOUT[:4]]
    fig, ax = plt.subplots(2, len(H), figsize=(5.2 * len(H), 7.5), squeeze=False)
    for j, e in enumerate(H):
        m0 = MAPS[e["idx"][0]]; weeks = int(e["t"][-1]) + 8
        rel = (e["inj"] - e["t"][0]).tolist()
        runs = {"treated (actual schedule)": (rel, "C0"), "untreated (counterfactual)": ([], "C3"),
                "stop after 3 injections": (rel[:3], "C2")}
        for r_, fn, lab in ((0, cst_from_map, "CST (µm)"), (1, fluid_from_map, "mean fluid thickness (µm)")):
            a = ax[r_, j]
            for name, (sch, col) in runs.items():
                y = fn(ot.simulate(models, codec, m0, e["s"], weeks, sch, device=DEV)[0])
                a.plot(np.mean(y, 0), col, label=name); a.fill_between(range(weeks + 1), y.min(0), y.max(0), color=col, alpha=.15)
            a.plot(e["t"] - e["t"][0], [fn(MAPS[i]) for i in e["idx"]], "ko", ms=4, label="observed")
            for t_ in rel: a.axvline(t_, color="g", alpha=.12)
            a.set(xlabel="week", ylabel=lab); a.set_title(f"{e['eye']} (arm {e['arm']})", fontsize=9)
    ax[0, 0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(WORK / "holdout_scenarios.png", dpi=110); plt.close("all")


if __name__ == "__main__":
    main()
