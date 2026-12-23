#!/usr/bin/env python3
"""Phase 3b - publication evaluation: nested patient-level CV, next-visit and restart tasks, ablations,
segmentation validity and (optionally) image metrics.

    python scripts/phase3b_evaluate.py --work outputs            # about 2.2 h on a Tesla T4

Image metrics need the OLIVES images, manifest_images.csv and seg_model.pt; --no-image-metrics skips them.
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
from scipy.stats import pearsonr, wilcoxon
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold


DEV = "cuda" if torch.cuda.is_available() else "cpu"
# ---- settings -------------------------------------------------------------------------------------------
ZDIM, EPOCHS, LR, DT = 32, 300, 2e-3, 2.0
ENS = 3                     # ensemble members per outer fold for the main twin
LAMBDA_R, L2_DELTA = 1.0, 0.01
RIDGE_GRID = [100, 300, 1000, 3000, 10000]
RUN_ABLATIONS = True        # +2 single-seed models per fold
RUN_IMAGE_METRICS = True    # section 7 (needs OLIVES images + seg_model.pt); skipped automatically if missing
N_OUTER, OUTER_SEED = 5, 2026
# assimilation blend for forecasts that restart from a follow-up scan (tasks B/C, image metrics):
#   pred(dt) = last_scan + w(dt) * (twin(dt) - last_scan),   w(dt) = W_INF * (1 - exp(-dt / TAU))
# (TAU, W_INF) are chosen in an inner patient-grouped CV of every outer fold (inner twins never see the inner-val eyes)
BLEND_TAUS = [1, 2, 4, 8, 16, 32, 64]
BLEND_WINF = [0.25, 0.5, 0.75, 1.0]
N_INNER = 3
AREA_MM2 = ot.CFG["LATERAL_MM"] * ot.CFG["SCAN_SPAN_MM"]

MAPS = CENTRE = None          # set in main()

def m_cst(m):    return m[..., :7, :, :].sum(-3)[..., CENTRE].mean(-1)                  # central subfield thickness, µm
def m_fluid(m):  return (m[..., 7, :, :] + m[..., 8, :, :]).mean((-1, -2)) * 1e-3 * AREA_MM2   # fluid volume, mm³
def m_height(m): return m[..., :7, :, :].sum(-3).max((-1, -2))                         # retinal height (apex–BM), µm
def m_layer(m):  return m[..., :7, :, :][..., CENTRE].mean(-1)                         # centre thickness per layer

def score(pred, truth, base):
    r = dict(cst_err=abs(m_cst(pred) - m_cst(truth)), fluid_err=abs(m_fluid(pred) - m_fluid(truth)),
             height_err=abs(m_height(pred) - m_height(truth)), map_mae=float(np.abs(pred[:7] - truth[:7]).mean()),
             d_cst_pred=m_cst(pred) - m_cst(base), d_cst_true=m_cst(truth) - m_cst(base),
             d_fluid_pred=m_fluid(pred) - m_fluid(base), d_fluid_true=m_fluid(truth) - m_fluid(base))
    for c, n in enumerate(ot.LAYERS):
        r[f"err_{n}"] = abs(m_layer(pred)[c] - m_layer(truth)[c])
    return r

# ---- twin training (as Phase 3 v3) ----------------------------------------------------------------------
def make_batch(be, Zall, rng, from_first=False):
    B = len(be)
    starts = [0 if from_first else int(rng.integers(0, len(e["t"]) - 1)) for e in be]
    t0 = np.array([e["t"][s] for e, s in zip(be, starts)], np.float32)
    H = int(np.ceil(max(e["t"][-1] - e["t"][s] for e, s in zip(be, starts)) / DT)) + 1
    K = max(len(e["inj"]) for e in be)
    inj = np.full((B, K), np.nan, np.float32)
    for i, e in enumerate(be): inj[i, :len(e["inj"])] = np.asarray(e["inj"]) + 1e-3
    z0 = np.stack([Zall[e["idx"][s]] for e, s in zip(be, starts)])
    zss = np.stack([Zall[e["idx"][0]] for e in be])
    tgt = [(i, int(round((e["t"][j] - e["t"][s]) / DT)), e["idx"][j], e["bcva"][j])
           for i, (e, s) in enumerate(zip(be, starts)) for j in range(s + 1, len(e["t"]))]
    return z0, zss, t0, inj, np.stack([e["s"] for e in be]), H, tgt

def T(*xs): return [torch.tensor(np.asarray(x), device=DEV) for x in xs]

def train_twin(tr_eyes, Zall, codec, seed, lin=True, l2d=L2_DELTA):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = ot.TwinODE(ZDIM, ot.N_STATIC, lin_delta=lin).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    V = torch.tensor(codec.V * codec.zs[:, None], dtype=torch.float32, device=DEV)
    Zt = torch.tensor(Zall, dtype=torch.float32, device=DEV)
    bs = min(16, len(tr_eyes))
    for ep in range(EPOCHS):
        perm = rng.permutation(len(tr_eyes))
        for b in range(0, len(perm), bs):
            be = [tr_eyes[i] for i in perm[b:b + bs]]
            z0, zss, t0, inj, S, H, tgt = make_batch(be, Zall, rng)
            if not tgt: continue
            z0, zss, t0, inj, S = T(z0, zss, t0, inj, S)
            traj = m.rollout(z0, S, t0, H, inj, dt=DT, z_ss=zss)
            bi = torch.tensor([x[0] for x in tgt], device=DEV); ti = torch.tensor([x[1] for x in tgt], device=DEV)
            zi = torch.tensor([x[2] for x in tgt], device=DEV)
            zp, zt = traj[bi, ti], Zt[zi]
            loss = ((zp - zt) @ V).pow(2).mean() + (zp - zt).pow(2).mean()
            bc = torch.tensor([x[3] for x in tgt], dtype=torch.float32, device=DEV); ok = torch.isfinite(bc)
            if ok.any():
                loss = loss + 0.1 * (m.bcva(zp[ok], S[bi[ok]]) - (bc[ok] - 65) / 15).pow(2).mean()
            if lin and l2d:
                loss = loss + l2d * sum(p.pow(2).sum() for n_, p in m.delta.named_parameters() if n_.endswith("weight"))
            sub = traj[:, ::4]
            r = m.scale_f * m.f(torch.cat([sub.reshape(-1, ZDIM), S.repeat_interleave(sub.shape[1], 0)], -1))
            loss = loss + LAMBDA_R * (r @ V).pow(2).mean() * 100
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        sch.step()
    return m.eval()

def forecast_from(models, codec, e, k, inj=None):
    """Forecast every visit after visit k of eye e, restarting from visit k's maps (k = 0: from baseline).
    The eye's baseline is its untreated state; injections before visit k are its history. Returns (n, C, gh, gw)."""
    inj = np.asarray(e["inj"] if inj is None else inj, float)
    wk = e["t"] - e["t"][k]
    pre, fut = (inj[inj < e["t"][k] - 1e-6] - e["t"][k]).tolist(), (inj[inj >= e["t"][k] - 1e-6] - e["t"][k]).tolist()
    sim, _ = ot.simulate(models, codec, MAPS[e["idx"][k]], e["s"], int(np.ceil(wk[-1])) + 1, fut, prior_inj=pre,
                         device=DEV, maps_ss=MAPS[e["idx"][0]] if k else None)
    sim = sim.mean(0)
    corr = 0.0
    if k:   # restart (as Phase 3): add back the part of the restart scan the 32-d code cannot represent
        corr = MAPS[e["idx"][k]] - np.maximum(codec.decode(codec.encode(MAPS[e["idx"][k]][None]))[0], 0)
    return np.stack([sim[int(round(wk[j]))] + corr for j in range(k + 1, len(e["t"]))])

# ---- assimilation blend (learned trust horizon) -----------------------------------------------------------
def blend_w(dt, p):
    tau, winf = p
    return winf * (1.0 - np.exp(-np.asarray(dt, float) / tau))
def blend(pred, last, dt, p):
    return last + blend_w(dt, p) * (pred - last)
BLEND_GRID = [(t, w) for t in BLEND_TAUS for w in BLEND_WINF] + [(1e-6, 1.0), (1.0, 0.0)]   # + pure twin, pure last scan

def tune_blend(tr, seed):
    """Inner GroupKFold by patient: train a twin (own codec) on the inner-train eyes, forecast every restart
    (k >= 1, all later visits) of the inner-val eyes, pick (TAU, W_INF) minimising the eye-level CST error.
    CST is linear in the maps, so the grid is evaluated on CST values directly."""
    rows = []
    for i, (itr, ite) in enumerate(GroupKFold(N_INNER).split(np.arange(len(tr)), groups=[e["pid"] for e in tr])):
        tr_i, va_i = [tr[x] for x in itr], [tr[x] for x in ite]
        cdc = ot.MapCodec().fit(MAPS[np.concatenate([e["idx"] for e in tr_i])], ZDIM)
        Zi = cdc.encode(MAPS).astype(np.float32)
        mi = [train_twin(tr_i, Zi, cdc, seed=seed + i)]
        for e in va_i:
            for k in range(1, len(e["t"]) - 1):
                pk = forecast_from(mi, cdc, e, k)
                c_last = m_cst(MAPS[e["idx"][k]])
                for j in range(k + 1, len(e["t"])):
                    rows.append((e["eye"], float(e["t"][j] - e["t"][k]), m_cst(pk[j - k - 1]), c_last, m_cst(MAPS[e["idx"][j]])))
    D = pd.DataFrame(rows, columns=["eye", "dt", "twin", "last", "truth"])
    score_ = {p: (D.assign(err=np.abs(blend(D.twin, D["last"], D.dt, p) - D.truth)).groupby("eye").err.mean().mean())
              for p in BLEND_GRID}
    best = min(score_, key=score_.get)
    return best, score_

# ---- comparators ------------------------------------------------------------------------------------------
RIDGE_TAUS = (3.0, 10.0, 30.0)
def ridge_X(e, Zall, t):
    x = np.concatenate([Zall[e["idx"][0]], e["s"], [1.0]])
    ph = np.stack([1 - np.exp(-np.asarray(t, float) / tb) for tb in RIDGE_TAUS], -1)
    return (ph[:, :, None] * x[None, None, :]).reshape(len(t), -1)
def ridge_fit(tr, Zall, a):
    X = np.concatenate([ridge_X(e, Zall, e["t"][1:] - e["t"][0]) for e in tr])
    Y = np.concatenate([Zall[e["idx"][1:]] - Zall[e["idx"][0]] for e in tr]); sx = X.std(0) + 1e-6
    return np.linalg.solve((X / sx).T @ (X / sx) + a * np.eye(X.shape[1]), (X / sx).T @ Y), sx
def ridge_pred(W, e, Zall, codec):
    w, sx = W
    return np.maximum(codec.decode(Zall[e["idx"][0]][None] + (ridge_X(e, Zall, e["t"][1:] - e["t"][0]) / sx) @ w), 0)
def ridge_tune(tr, Zall, codec):
    """inner patient-grouped CV over RIDGE_GRID -> best alpha (eye-level CST error)"""
    errs = {a: [] for a in RIDGE_GRID}
    for itr, ite in GroupKFold(4).split(np.arange(len(tr)), groups=[e["pid"] for e in tr]):
        tr_i, te_i = [tr[i] for i in itr], [tr[i] for i in ite]
        for a in RIDGE_GRID:
            W = ridge_fit(tr_i, Zall, a)
            errs[a] += [np.mean(np.abs(m_cst(ridge_pred(W, e, Zall, codec)) - m_cst(MAPS[e["idx"][1:]]))) for e in te_i]
    return min(RIDGE_GRID, key=lambda a: np.mean(errs[a]))

def cohort_changes(tr):
    """training-eye map changes: from baseline (dt since baseline) and between consecutive visits (dt of the step)"""
    base = [(e["t"][j] - e["t"][0], MAPS[e["idx"][j]] - MAPS[e["idx"][0]]) for e in tr for j in range(1, len(e["t"]))]
    step = [(e["t"][j + 1] - e["t"][j], e["t"][j] - e["t"][0], MAPS[e["idx"][j + 1]] - MAPS[e["idx"][j]])
            for e in tr for j in range(1, len(e["t"]) - 1)]
    return base, step
def cohort_mean(dm, dt, tol=4.0):
    near = [d for w, d in dm if abs(w - dt) <= tol] or [d for _, d in dm]
    return np.mean(near, 0)

def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); adj = np.empty_like(ps); m = len(ps); run = 0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i]); adj[i] = min(run, 1.0)
    return adj

def eye_table(D, ref="twin", metrics=("cst_err", "fluid_err", "height_err", "map_mae"), n_boot=5000, seed=0):
    E = D.groupby(["eye", "pid", "method"])[list(metrics)].mean().unstack("method")
    P = E.groupby(level="pid").mean(); pid_ = P.index.values
    rng = np.random.default_rng(seed); boot = [rng.choice(pid_, len(pid_)) for _ in range(n_boot)]
    rows = []
    for m in E[metrics[0]].columns:
        row = {"method": m, "eyes": int(E[metrics[0]][m].notna().sum()), "patients": len(pid_)}
        for k in metrics:
            bs = [P[k][m].loc[b].mean() for b in boot]
            row[k] = E[k][m].mean(); row[k + " 95%CI"] = f"[{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}]"
        if m != ref:
            row["ref better (CST)"] = f"{int((E['cst_err'][ref] < E['cst_err'][m]).sum())}/{len(E)}"
            row["p_CST"] = wilcoxon(E["cst_err"][ref], E["cst_err"][m], nan_policy="omit").pvalue
            row["p_fluid"] = wilcoxon(E["fluid_err"][ref], E["fluid_err"][m], nan_policy="omit").pvalue
        g = D[D.method == m]
        if g.d_cst_true.var() > 0 and g.d_cst_pred.var() > 0:
            row["R2 dCST"] = 1 - ((g.d_cst_pred - g.d_cst_true) ** 2).sum() / ((g.d_cst_true - g.d_cst_true.mean()) ** 2).sum()
            row["r dCST"] = pearsonr(g.d_cst_pred, g.d_cst_true)[0]
            row["R2 dFluid"] = 1 - ((g.d_fluid_pred - g.d_fluid_true) ** 2).sum() / ((g.d_fluid_true - g.d_fluid_true.mean()) ** 2).sum()
        rows.append(row)
    out = pd.DataFrame(rows).set_index("method")
    for c in ("p_CST", "p_fluid"):
        if c in out:
            ok = out[c].notna(); out.loc[ok, c + " (Holm)"] = holm(out.loc[ok, c].values)
    return out.round(4)

def row(tab, m, k="cst_err"):
    return f"{tab.loc[m, k]:.1f} {tab.loc[m, k + ' 95%CI']}" if m in tab.index else "n/a"


def main():
    global EPOCHS, ENS, RUN_ABLATIONS, RUN_IMAGE_METRICS, MAPS, CENTRE
    p = parser(__doc__)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--ensemble", type=int, default=3)
    p.add_argument("--no-ablations", action="store_true")
    p.add_argument("--no-image-metrics", action="store_true")
    args = p.parse_args()
    WORK = setup(args)
    EPOCHS, ENS = args.epochs, args.ensemble
    RUN_ABLATIONS, RUN_IMAGE_METRICS = not args.no_ablations, not args.no_image_metrics
    OUT = WORK / "publication_eval"; OUT.mkdir(exist_ok=True)

    F = pd.read_csv(ot.artifact("features_volumes.csv"))
    Z = np.load(ot.artifact("feature_maps.npz"), allow_pickle=True)
    MAPS = Z["maps"].astype(np.float32); assert (Z["volume_id"] == F.volume_id.values).all()
    FALL = F.copy()
    F = F[F.study_eye.astype(bool)]

    eyes = []
    for e, g in F.groupby("eye_uid"):
        g = g.sort_values("week")
        if len(g) < 2: continue
        t = g.week.values.astype(np.float32)
        inj = t[g.injection.fillna(0).values > 0] if "injection" in g else t.copy()
        bcva = g.BCVA.values.astype(np.float32)
        arm = g.arm.iloc[0]
        eyes.append(dict(eye=e, pid=e.split("/")[1][:4], idx=g.index.values, t=t, inj=inj, bcva=bcva, arm=arm,
                         s=ot.static_covariates("DME", bcva[0], arm), vids=g.volume_id.values))
    print(len(eyes), "study eyes /", len({e['pid'] for e in eyes}), "patients; visits per eye: median",
          int(np.median([len(e["t"]) for e in eyes])), "range", min(len(e["t"]) for e in eyes), "-", max(len(e["t"]) for e in eyes))

    CENTRE = ot._centre_mask(MAPS.shape[2:])

    pids = sorted({e["pid"] for e in eyes})
    rng_o = np.random.default_rng(OUTER_SEED); perm_p = rng_o.permutation(pids)
    fold_of = {p: i % N_OUTER for i, p in enumerate(perm_p)}          # balanced random patient folds
    REC, FOLD_MODELS, BLEND_LOG, t_all = [], {}, [], time.time()
    for fold in range(N_OUTER):
        te = [e for e in eyes if fold_of[e["pid"]] == fold]; tr = [e for e in eyes if fold_of[e["pid"]] != fold]
        t_ = time.time()
        codec = ot.MapCodec().fit(MAPS[np.concatenate([e["idx"] for e in tr])], ZDIM)
        Zall = codec.encode(MAPS).astype(np.float32)
        twin = [train_twin(tr, Zall, codec, seed=1000 * fold + s) for s in range(ENS)]
        abl = {}
        if RUN_ABLATIONS:
            abl["twin_MLP_effect"] = [train_twin(tr, Zall, codec, seed=1000 * fold + 77, lin=False)]
            tr_q4 = [dict(e, inj=np.arange(e["t"][0], e["t"][-1] + 4, 4.0)) for e in tr]
            abl["twin_no_dosing_timing"] = ([train_twin(tr_q4, Zall, codec, seed=1000 * fold + 78)], True)
        alpha = ridge_tune(tr, Zall, codec); W = ridge_fit(tr, Zall, alpha)
        BP, bscore = tune_blend(tr, seed=1000 * fold + 500)
        BLEND_LOG.append(dict(fold=fold, tau=BP[0], w_inf=BP[1], inner_cst=bscore[BP],
                              inner_cst_pure_twin=bscore[(1e-6, 1.0)], inner_cst_last_scan=bscore[(1.0, 0.0)]))
        dm_base, dm_step = cohort_changes(tr)
        FOLD_MODELS[fold] = dict(codec=codec, models=twin, test_eyes=[e["eye"] for e in te], blend=BP)
        for e in te:
            base = MAPS[e["idx"][0]]
            # ---- task A: long-horizon from the baseline scan ----
            preds = {"twin": forecast_from(twin, codec, e, 0), "ridge": ridge_pred(W, e, Zall, codec)}
            for name, v in abl.items():
                if isinstance(v, tuple):     # trained without dosing timing -> also predicted with a fixed 4-weekly schedule
                    preds[name] = forecast_from(v[0], codec, e, 0, inj=np.arange(e["t"][0], e["t"][-1] + 4, 4.0))
                else:
                    preds[name] = forecast_from(v, codec, e, 0)
            for j in range(1, len(e["t"])):
                truth, dt = MAPS[e["idx"][j]], float(e["t"][j] - e["t"][0])
                allp = dict({k: p[j - 1] for k, p in preds.items()}, LOCF=base, cohort_mean=base + cohort_mean(dm_base, dt))
                for name, p in allp.items():
                    REC.append(dict(task="A_from_baseline", fold=fold, eye=e["eye"], pid=e["pid"], arm=e["arm"], k=0,
                                    dt=dt, method=name, **score(p, truth, base)))
            # ---- tasks B/C: restart from visit k (k = 1, 2) and the next-visit task ----
            for k in (1, 2):
                if len(e["t"]) < k + 2: continue
                pk = forecast_from(twin, codec, e, k)
                for j in range(k + 1, len(e["t"])):
                    truth, dt = MAPS[e["idx"][j]], float(e["t"][j] - e["t"][k])
                    last = MAPS[e["idx"][k]]
                    for name, p in (("twin", pk[j - k - 1]), ("twin_blend", blend(pk[j - k - 1], last, dt, BP)), ("LOCF", last)):
                        REC.append(dict(task="C_restart", fold=fold, eye=e["eye"], pid=e["pid"], arm=e["arm"], k=k, dt=dt,
                                        method=name, **score(p, truth, MAPS[e["idx"][k]])))
            for j in range(1, len(e["t"]) - 1):             # next visit: from visit j (>= 1, history known) predict j+1
                pj = forecast_from(twin, codec, dict(e, t=e["t"][:j + 2], idx=e["idx"][:j + 2]), j)[0]
                truth, last = MAPS[e["idx"][j + 1]], MAPS[e["idx"][j]]
                dts = float(e["t"][j + 1] - e["t"][j])
                near = [d for w, _, d in dm_step if abs(w - dts) <= 2] or [d for _, _, d in dm_step]
                for name, p in (("twin", pj), ("twin_blend", blend(pj, last, dts, BP)), ("copy_last_visit", last),
                                ("cohort_step", last + np.mean(near, 0))):
                    REC.append(dict(task="B_next_visit", fold=fold, eye=e["eye"], pid=e["pid"], arm=e["arm"], k=j, dt=dts,
                                    method=name, **score(p, truth, last)))
        print(f"outer fold {fold}: {len(tr)} train / {len(te)} test eyes, ridge alpha={alpha}, blend tau={BP[0]:g} w_inf={BP[1]}, "
              f"{(time.time() - t_) / 60:.1f} min (total {(time.time() - t_all) / 60:.1f})", flush=True)
    R = pd.DataFrame(REC); R.to_csv(OUT / "ncv_records.csv", index=False)
    BL = pd.DataFrame(BLEND_LOG); BL.to_csv(OUT / "blend_params.csv", index=False); print(BL.round(2))
    print(R.groupby(["task", "method"]).size())

    A = R[R.task == "A_from_baseline"]
    TAB_A = eye_table(A[~A.method.isin(["twin_MLP_effect", "twin_no_dosing_timing"])])
    print(TAB_A); TAB_A.to_csv(OUT / "table_A_long_horizon.csv")
    A_h = A.assign(horizon=pd.cut(A.dt, [0, 12, 26, 52, 78, 200], labels=["≤12", "12–26", "26–52", "52–78", ">78"]))
    HZ = A_h.groupby(["horizon", "method"], observed=True).cst_err.mean().unstack().round(1)
    print(HZ); HZ.to_csv(OUT / "table_A_by_horizon.csv")
    LAY = A[A.method.isin(["twin", "ridge", "cohort_mean", "LOCF"])].groupby("method")[[f"err_{n}" for n in ot.LAYERS]].mean().round(1)
    print("per-layer centre-thickness MAE (µm):"); print(LAY); LAY.to_csv(OUT / "table_A_per_layer.csv")

    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
    for m, c in (("twin", "C0"), ("ridge", "C2"), ("cohort_mean", "C1"), ("LOCF", "C3")):
        g = A_h[A_h.method == m].groupby("horizon", observed=True).cst_err
        ax[0].errorbar(range(len(g.mean())), g.mean(), yerr=g.sem(), color=c, marker="o", label=m, capsize=3)
    ax[0].set(xticks=range(len(HZ.index)), xticklabels=HZ.index, xlabel="weeks since baseline", ylabel="CST abs. error (µm)",
              title="Forecast error by horizon"); ax[0].legend()
    g = A[A.method == "twin"]
    ax[1].scatter(g.d_cst_true, g.d_cst_pred, s=8, alpha=.5); lim = [g[["d_cst_true", "d_cst_pred"]].min().min(), g[["d_cst_true", "d_cst_pred"]].max().max()]
    ax[1].plot(lim, lim, "k--", lw=1); ax[1].set(xlabel="real ΔCST from baseline (µm)", ylabel="twin ΔCST (µm)",
                                                 title=f"Predicted vs real change (r={pearsonr(g.d_cst_true, g.d_cst_pred)[0]:.2f})")
    mean_, diff_ = (g.d_cst_true + g.d_cst_pred) / 2, g.d_cst_pred - g.d_cst_true
    ax[2].scatter(mean_, diff_, s=8, alpha=.5); b, sd = diff_.mean(), diff_.std()
    for y_, ls in ((b, "-"), (b + 1.96 * sd, "--"), (b - 1.96 * sd, "--")): ax[2].axhline(y_, color="k", ls=ls, lw=1)
    ax[2].set(xlabel="mean of real and predicted ΔCST", ylabel="predicted − real (µm)",
              title=f"Bland–Altman: bias {b:.1f} µm, LoA ±{1.96 * sd:.0f} µm")
    plt.tight_layout(); plt.savefig(OUT / "fig_long_horizon.png", dpi=150); plt.close("all")

    B = R[R.task == "B_next_visit"]
    TAB_B = eye_table(B, ref="twin_blend"); print(TAB_B); TAB_B.to_csv(OUT / "table_B_next_visit.csv")

    C = pd.concat([A[A.method.isin(["twin", "LOCF"])], R[R.task == "C_restart"]])
    C = C.assign(horizon=pd.cut(C.dt, [0, 12, 26, 52, 200], labels=["≤12", "12–26", "26–52", ">52"]))
    TAB_C = C.groupby(["k", "method", "horizon"], observed=True).cst_err.mean().unstack().round(1)
    print(TAB_C); TAB_C.to_csv(OUT / "table_C_restart.csv")
    TAB_C_eye = {k: eye_table(C[(C.k == k) & ((k > 0) | (C.method != "twin_blend"))][["eye", "pid", "method", "cst_err", "fluid_err", "height_err", "map_mae",
                                           "d_cst_pred", "d_cst_true", "d_fluid_pred", "d_fluid_true"]],
                           ref="twin_blend" if k else "twin") for k in (0, 1, 2)}
    for k, tb in TAB_C_eye.items():
        print(f"restart after visit {k}:"); print(tb[["eyes", "cst_err", "cst_err 95%CI", "fluid_err", "ref better (CST)", "p_CST"]].dropna(axis=1, how="all"))

    if RUN_ABLATIONS:
        TAB_ABL = eye_table(A[A.method.isin(["twin", "twin_MLP_effect", "twin_no_dosing_timing", "ridge"])])
        print(TAB_ABL); TAB_ABL.to_csv(OUT / "table_ablations.csv")
        print("Note: the main twin is a", ENS, "-member ensemble; ablations are single models — compare R² / paired tests with that in mind.")

    from sklearn.metrics import roc_auc_score
    S6 = {}
    v = FALL.dropna(subset=["CST", "CST_seg"])
    v = v[v.CST > 0]
    S6["CST"] = dict(n=len(v), pearson_r=pearsonr(v.CST, v.CST_seg)[0], MAE_um=float((v.CST - v.CST_seg).abs().mean()),
                     bias_um=float((v.CST_seg - v.CST).mean()), LoA_um=float(1.96 * (v.CST_seg - v.CST).std()))
    for lab, col in (("IRF", "IRF_vol_mm3"), ("SRF", "SRF_vol_mm3")):
        w = FALL.dropna(subset=[lab, col])
        w = w[w[lab].isin([0, 1])]
        if w[lab].nunique() == 2:
            rng = np.random.default_rng(0); pts = w.patient.unique() if "patient" in w else w.eye_uid.unique()
            key = "patient" if "patient" in w else "eye_uid"
            bs = []
            for _ in range(2000):
                sel = w[w[key].isin(rng.choice(pts, len(pts)))]
                if sel[lab].nunique() == 2: bs.append(roc_auc_score(sel[lab], sel[col]))
            S6[lab] = dict(n=len(w), positives=int(w[lab].sum()), AUROC=roc_auc_score(w[lab], w[col]),
                           AUROC_95CI=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    print(json.dumps(S6, indent=1, default=float))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].scatter(v.CST, v.CST_seg, s=5, alpha=.4); ax[0].plot([150, 900], [150, 900], "k--", lw=1)
    ax[0].set(xlabel="clinical CST (OLIVES, µm)", ylabel="CST from our segmentation (µm)", title=f"r = {S6['CST']['pearson_r']:.3f}")
    d = v.CST_seg - v.CST; ax[1].scatter((v.CST + v.CST_seg) / 2, d, s=5, alpha=.4)
    for y_, ls in ((d.mean(), "-"), (d.mean() + 1.96 * d.std(), "--"), (d.mean() - 1.96 * d.std(), "--")): ax[1].axhline(y_, color="k", ls=ls, lw=1)
    ax[1].set(xlabel="mean CST (µm)", ylabel="ours − clinical (µm)", title="Bland–Altman")
    plt.tight_layout(); plt.savefig(OUT / "fig_segmentation_validity.png", dpi=150); plt.close("all")

    N_PAIRS = 4
    IMG = None
    if RUN_IMAGE_METRICS:
        try:
            IMGS = pd.read_csv(ot.artifact("manifest_images.csv"))
            tw = ot.DigitalTwin.__new__(ot.DigitalTwin); tw.dev = DEV          # segmentation only; dynamics = fold models
            ck = torch.load(ot.artifact("seg_model.pt"), map_location=DEV, weights_only=False)
            tw.seg = ot.build_seg_model(ck.get("arch", "Unet"), ck.get("encoder", "resnet34"), pretrained=False).to(DEV)
            tw.seg.load_state_dict(ck["state_dict"]); tw.seg.eval()
            from skimage.metrics import structural_similarity as ssim_f, peak_signal_noise_ratio as psnr_f
            try:
                import lpips; LP = lpips.LPIPS(net="alex", verbose=False).to(DEV)
            except Exception as ex:
                LP = None; print("LPIPS unavailable:", ex)
            from scipy.ndimage import gaussian_filter
            def bm_row(img):
                s = gaussian_filter(img, 5).sum(1); H = len(s); return H // 2 + int(np.argmax(s[H // 2:]))
            def crop(img, bm, H=448):
                top = bm - int(0.8 * H); pad = np.pad(img, ((H, H), (0, 0))); return pad[top + H: top + 2 * H]
            def mid_bscan(vid):
                p = IMGS[IMGS.volume_id == vid].sort_values("slice").path.tolist()
                return ot.to_canvas(ot.read_gray(p[len(p) // 2]))[0], p
            def lp(a, b):
                if LP is None: return np.nan
                ta = torch.tensor(a[None, None] * 2 - 1, dtype=torch.float32, device=DEV).repeat(1, 3, 1, 1)
                tb = torch.tensor(b[None, None] * 2 - 1, dtype=torch.float32, device=DEV).repeat(1, 3, 1, 1)
                with torch.no_grad(): return float(LP(ta, tb))
            recs = []
            for fold, fm in FOLD_MODELS.items():
                tw.codec, tw.models = fm["codec"], fm["models"]
                for e in [x for x in eyes if x["eye"] in fm["test_eyes"]]:
                    js = list(range(1, len(e["t"]) - 1))
                    for j in np.random.default_rng(0).permutation(js)[:N_PAIRS]:
                        last_img, paths = mid_bscan(e["vids"][j]); truth_img, _ = mid_bscan(e["vids"][j + 1])
                        inj = np.asarray(e["inj"], float); tj = e["t"][j]; dts = float(e["t"][j + 1] - tj)
                        tw.load_scan(paths, bcva0=e["bcva"][0], prior_inj=(inj[inj < tj - 1e-6] - tj).tolist(), arm=e["arm"],
                                     maps_ss=MAPS[e["idx"][0]])
                        tw.run({"next": (inj[inj >= tj - 1e-6] - tj).tolist()}, int(np.ceil(dts)))
                        pred_img = tw.predicted_bscan("next", int(round(dts)))
                        mp = tw.sim["next"]["maps"]; w_ = float(blend_w(dts, fm["blend"]))
                        tw.sim["blend"] = dict(tw.sim["next"], maps=mp[:, :1] + w_ * (mp - mp[:, :1])); tw._cache = {}
                        blend_img = tw.predicted_bscan("blend", int(round(dts)))
                        tb_ = bm_row(truth_img)
                        for name, im in (("twin", pred_img), ("twin_blend", blend_img), ("copy_last_visit", last_img)):
                            a, b = crop(im, bm_row(im)), crop(truth_img, tb_)
                            recs.append(dict(eye=e["eye"], pid=e["pid"], j=int(j), method=name,
                                             SSIM=ssim_f(a, b, data_range=1.0), PSNR=psnr_f(b, a, data_range=1.0), LPIPS=lp(a, b)))
            IMG = pd.DataFrame(recs); IMG.to_csv(OUT / "image_metrics_records.csv", index=False)
            E7 = IMG.groupby(["eye", "method"])[["SSIM", "PSNR", "LPIPS"]].mean().unstack()
            TAB_7 = E7.mean().unstack(0).round(4)
            for k in ("SSIM", "PSNR", "LPIPS"):
                if E7[k].notna().all().all():
                    for m_ in ("twin", "twin_blend"):
                        TAB_7.loc[m_, f"p_{k}"] = wilcoxon(E7[k][m_], E7[k]["copy_last_visit"], nan_policy="omit").pvalue
            print(TAB_7); TAB_7.to_csv(OUT / "table_image_metrics.csv")
            print("For reference (other papers, different protocols, NOT directly comparable): Emara et al. 2026 SSIM 0.276, "
                  "PSNR 19.05, LPIPS 0.263; STE-ACD (as re-run by Emara) SSIM 0.319, PSNR 19.73, LPIPS 0.369.")
        except Exception as ex:
            print("Section 7 skipped:", repr(ex)[:300])

    SUMMARY = dict(
        n_eyes=int(A.eye.nunique()), n_patients=int(A.pid.nunique()), outer_folds=N_OUTER, ensemble=ENS, epochs=EPOCHS,
        long_horizon={m: dict(cst=row(TAB_A, m), fluid=row(TAB_A, m, "fluid_err"), R2_dCST=TAB_A.loc[m].get("R2 dCST"),
                              p_vs_twin_holm=TAB_A.loc[m].get("p_CST (Holm)")) for m in TAB_A.index},
        next_visit={m: dict(cst=row(TAB_B, m), height=row(TAB_B, m, "height_err"), fluid=row(TAB_B, m, "fluid_err"),
                            p_vs_twin_holm=TAB_B.loc[m].get("p_CST (Holm)")) for m in TAB_B.index},
        blend_params=BLEND_LOG,
        restart={f"k={k}": {m: dict(cst=row(tb, m), p_vs_ref_holm=tb.loc[m].get("p_CST (Holm)")) for m in tb.index}
                 for k, tb in TAB_C_eye.items()},
        segmentation=S6,
        image_metrics=None if IMG is None else json.loads(TAB_7.to_json()))
    json.dump(SUMMARY, open(OUT / "publication_summary.json", "w"), indent=2, default=float)
    print(json.dumps(SUMMARY, indent=1, default=float)[:4000])
    print("\nAll tables/figures ->", OUT)


if __name__ == "__main__":
    main()
