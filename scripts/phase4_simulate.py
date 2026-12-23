#!/usr/bin/env python3
"""Phase 4 - build the 3D digital twin of one eye: observe, simulate dosing scenarios, personalise, render.

    python scripts/phase4_simulate.py --work outputs                       # a held-out test eye
    python scripts/phase4_simulate.py --work outputs --scan-dir my_volume  # 49 Spectralis B-scans

Needs seg_model.pt and twin_model.pt in --work (plus the Phase 0/2 tables when no --scan-dir is given).
Sections 5-9 are reconstructed (the archived notebook is truncated there).
"""
import copy
import json
from pathlib import Path

from _common import ot, parser, setup

import imageio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    p = parser(__doc__)
    p.add_argument("--scan-dir", default=None, help="folder with the B-scans of a new macular volume")
    p.add_argument("--bcva", type=float, default=float("nan"), help="ETDRS letters for --scan-dir")
    p.add_argument("--prior-inj", type=float, nargs="*", default=[], help="earlier injection weeks (negative)")
    p.add_argument("--arm", choices=["M", "T", "G"], default=None)
    p.add_argument("--eye", default=None, help='test eye, e.g. "DME/0201GOD/OD"')
    p.add_argument("--horizon", type=int, default=52, help="weeks to simulate")
    p.add_argument("--video-every", type=int, default=2, help="render one video frame every N weeks")
    p.add_argument("--assim-visit", type=int, default=2, help="0-based follow-up visit to assimilate (0 = off)")
    args = p.parse_args()
    WORK = setup(args)

    # Chrome for kaleido (3D -> PNG/MP4). If this fails, videos fall back to a matplotlib renderer automatically.
    try:
        import kaleido; kaleido.get_chrome_sync(); print("kaleido + Chrome ready")
    except Exception as e:
        print("kaleido/Chrome not available, matplotlib renderer will be used:", str(e)[:150])

    IMGS = pd.read_csv(ot.artifact("manifest_images.csv")) if not args.scan_dir else None
    tw = ot.DigitalTwin(ot.artifact("seg_model.pt"), ot.artifact("twin_model.pt"))
    HOLDOUT = tw.tck.get("holdout_eyes", [])
    print("twin ensemble:", len(tw.models), "members; learned drug half-life (wk):", np.round(tw.tck["taus"], 2))
    print("held-out eyes:", HOLDOUT)
    OUT = WORK / "twin_outputs"; OUT.mkdir(exist_ok=True)

    NEW_SCAN_DIR = args.scan_dir
    BCVA0, PRIOR_INJ, ARM = args.bcva, args.prior_inj, args.arm    # ARM: M monthly, T treat-and-extend, G T&E + laser
    HORIZON = args.horizon

    if NEW_SCAN_DIR:
        files = sorted([p for p in Path(NEW_SCAN_DIR).iterdir() if p.suffix.lower() in ot.IMG_EXT],
                       key=lambda p: int(([0] + [int(x) for x in __import__("re").findall(r"\d+", p.stem)])[-1]))
        paths, EYE = [str(p) for p in files], None
    else:
        FEAT = pd.read_csv(ot.artifact("features_volumes.csv"))
        # demo eye: the TEST eye whose disease changed most over its real follow-up (a mild, almost-dry eye shows nothing)
        cands = HOLDOUT or FEAT[FEAT.get("study_eye", True) == True].eye_uid.unique().tolist()
        tab = []
        for e_ in cands:
            g_ = FEAT[FEAT.eye_uid == e_].sort_values("week")
            tab.append(dict(eye=e_, visits=len(g_), weeks=round(g_.week.max()), CST_first=round(g_.CST_seg.iloc[0]),
                            CST_last=round(g_.CST_seg.iloc[-1]), fluid_first=round(g_.fluid_vol_mm3.iloc[0], 2),
                            fluid_last=round(g_.fluid_vol_mm3.iloc[-1], 2)))
        tab = pd.DataFrame(tab); tab["CST_change"] = tab.CST_first - tab.CST_last
        tab = tab.sort_values("CST_change", ascending=False); print(tab)
        EYE_PICK = args.eye
        ok = tab[tab.visits >= 10]
        EYE = EYE_PICK or (ok if len(ok) else tab).eye.iloc[0]
        ev = FEAT[FEAT.eye_uid == EYE].sort_values("week")       # real weeks + injections (from Phase 2)
        v0 = ev.iloc[0]
        paths = IMGS[IMGS.volume_id == v0.volume_id].sort_values("slice").path.tolist()
        BCVA0 = v0.get("BCVA", np.nan); ARM = v0.get("arm", None)
        print("eye", EYE, "visits at weeks", ev.week.tolist())
    tw.load_scan(paths, bcva0=BCVA0, prior_inj=PRIOR_INJ, arm=ARM)
    if EYE is not None:   # GROUND TRUTH: segment every real visit of this eye (aligned to the baseline on Bruch's membrane)
        visit_paths = lambda vid: IMGS[IMGS.volume_id == vid].sort_values("slice").path.tolist()
        # real visits within the horizon (+ the first one after it, so the ground truth can be blended up to week HORIZON)
        ev_h = ev[ev.week <= HORIZON]; ev_h = pd.concat([ev_h, ev[ev.week > HORIZON].head(1)])
        tw.add_observations([(float(r.week), visit_paths(r.volume_id)) for _, r in ev_h.iterrows()])
        print("ground truth:", len(tw.obs), "real visits at weeks", [round(o["week"]) for o in tw.obs])
    print({k: round(v, 3) for k, v in tw.feat0.items() if k in ("CST_seg", "IRF_vol_mm3", "SRF_vol_mm3", "TOTAL_I")})

    SCEN = ot.make_schedules(HORIZON)          # every scenario runs to HORIZON; loading_then_PRN is decided by the twin
    if EYE is not None:   # the eye's real injection schedule (visits) -> lets us validate against reality
        inj_w = ev.week[ev.injection.fillna(1) > 0] if "injection" in ev else ev.week
        SCEN["actual_schedule"] = [float(w) for w in inj_w if w <= HORIZON]
    tw.run(SCEN, HORIZON)
    for k_, r_ in tw.sim.items():
        print(f"{k_:18s} injections at weeks {[round(w) for w in r_['schedule']]}")
    M = tw.metrics()
    M.to_csv(OUT / "twin_metrics.csv", index=False)

    fig, ax = plt.subplots(1, 4, figsize=(22, 4.2))
    for a, k, lab in zip(ax, ["CST", "IRF_mm3", "SRF_mm3", "BCVA"], ["CST (µm)", "IRF volume (mm³)", "SRF volume (mm³)", "BCVA (letters)"]):
        for j, (name, g) in enumerate(M.groupby("scenario", sort=False)):
            a.plot(g.week, g[k], color=f"C{j}", label=name.replace("_", " "))
            a.fill_between(g.week, g[k + "_lo"], g[k + "_hi"], color=f"C{j}", alpha=.15)
        if EYE is not None:
            obs = FEAT[(FEAT.eye_uid == EYE) & (FEAT.week <= HORIZON)].sort_values("week")
            col = {"CST": "CST_seg", "IRF_mm3": "IRF_vol_mm3", "SRF_mm3": "SRF_vol_mm3", "BCVA": "BCVA"}[k]
            if col in obs: a.plot(obs.week, obs[col], "ko", label="observed (real)")
        a.set(title=lab, xlabel="week")
    ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(OUT / "scenario_curves.png", dpi=110); plt.close("all")
    print("⚠ 'untreated' is a counterfactual extrapolation — no untreated eyes exist in OLIVES.")

    last = M[M.week == HORIZON].set_index("scenario")
    first = M[M.week == 0].set_index("scenario")
    cols = [l + "_C" for l in ot.LAYERS] + ["CST", "IRF_mm3", "SRF_mm3", "BCVA"]
    delta = (last[cols] - first[cols]).round(3)
    print(delta)

    VIDEO_EVERY = args.video_every
    ASSIM_VISIT = args.assim_visit
    ZM = np.load(ot.artifact("feature_maps.npz"), allow_pickle=True) if EYE is not None else None
    try:                           # learned blend from 03b (attach the 03b output to use it); otherwise its median values
        BLD = pd.read_csv(ot.artifact("blend_params.csv")); BLEND = (float(BLD.tau.median()), float(BLD.w_inf.median()))
    except Exception:
        BLEND = (64.0, 0.75)
    print("assimilation blend: TAU = %g weeks, W_INF = %g" % BLEND)
    blend_w = lambda dt: BLEND[1] * (1 - np.exp(-np.asarray(dt, float) / BLEND[0]))
    VID2I = {v: i for i, v in enumerate(ZM["volume_id"])} if ZM is not None else {}

    def eye_maps(volume_ids):
        return ZM["maps"][[VID2I[v] for v in volume_ids]].astype(np.float32)

    M_BASE = M.copy()
    if EYE is not None and ASSIM_VISIT and len(ev) > ASSIM_VISIT + 1:
        vA = ev.iloc[ASSIM_VISIT]; tA = float(vA.week)
        injA = np.array(SCEN["actual_schedule"], float)
        past = (injA[injA < tA - 1e-6] - tA).tolist(); fut = (injA[injA >= tA - 1e-6] - tA).tolist()
        twA = copy.copy(tw)                                         # shares the loaded models
        twA.load_scan(IMGS[IMGS.volume_id == vA.volume_id].sort_values("slice").path.tolist(), bcva0=BCVA0, arm=ARM,
                      prior_inj=past, maps_ss=eye_maps([ev.volume_id.iloc[0]])[0])
        HA = int(np.ceil(HORIZON - tA))
        twA.run({"actual_schedule": fut, "untreated": [], "stop_now": []}, HA)
        MR = twA.metrics(); MR["week"] = MR.week + tA                # plain restart (no blend), for comparison
        twA.apply_blend(*BLEND)
        MA = twA.metrics(); MA["week"] = MA.week + tA                # back to weeks since baseline
        MA.to_csv(OUT / "twin_metrics_assimilated.csv", index=False)
        rows = []
        for _, r in ev.iloc[ASSIM_VISIT + 1:].iterrows():
            w = int(round(r.week))
            if w > HORIZON: continue
            b = M_BASE[(M_BASE.scenario == "actual_schedule") & (M_BASE.week == w)].iloc[0]
            pick = lambda D: D[D.scenario == "actual_schedule"].iloc[(D[D.scenario == "actual_schedule"].week - w).abs().argmin()]
            a, a0 = pick(MA), pick(MR)
            rows.append(dict(week=w, CST_real=r.CST_seg, CST_twin_baseline=b.CST_scan, CST_twin_restart=a0.CST_scan,
                             CST_twin_assimilated=a.CST_scan, CST_last_seen=vA.CST_seg, fluid_real=r.fluid_vol_mm3,
                             fluid_twin_baseline=b.fluid_scan, fluid_twin_restart=a0.fluid_scan,
                             fluid_twin_assimilated=a.fluid_scan, fluid_last_seen=vA.fluid_vol_mm3))
        ASSIM = pd.DataFrame(rows); print(ASSIM.round(3))
        for q in ("CST", "fluid"):
            print(q, "MAE  baseline-twin %.3f | plain restart %.3f | assimilated (blend) %.3f | last seen %.3f" % tuple(
                (ASSIM[f"{q}_{m}"] - ASSIM[f"{q}_real"]).abs().mean()
                for m in ("twin_baseline", "twin_restart", "twin_assimilated", "last_seen")))
        fig, ax = plt.subplots(1, 2, figsize=(14, 4))
        for a_, k, col in ((ax[0], "CST", "CST_seg"), (ax[1], "fluid (mm³)", "fluid_vol_mm3")):
            for MM, sc_, c, ls, lab in ((M_BASE, "actual_schedule", "C0", "-", "twin from baseline"),
                                        (MR, "actual_schedule", "C1", "--", "restart from latest scan (no blend)"),
                                        (MA, "actual_schedule", "C2", "-", "restart + learned blend (best on average)"),
                                        (MA, "stop_now", "C3", "-", "restart + blend, stop injections now")):
                g = MM[MM.scenario == sc_]
                a_.plot(g.week, g.CST_scan if k == "CST" else g.fluid_scan, color=c, ls=ls, label=lab)
            a_.plot(ev.week, ev[col], "ko", label="observed"); a_.axvline(tA, color="gray", ls="--", label="assimilated scan")
            a_.set(title=k, xlabel="week since baseline"); a_.legend(fontsize=8)
        plt.tight_layout(); plt.savefig(OUT / "assimilation.png", dpi=110); plt.close("all")
        # interactive (a frame every 4 weeks) + week-by-week video: continue vs stop injections from the assimilated scan
        twA.add_observations([(float(r.week) - tA, visit_paths(r.volume_id)) for _, r in ev_h.iterrows() if r.week >= tA - 1e-6])
        P3A = ["observed", "actual_schedule", "stop_now"]          # real | predicted (continue) | predicted (stop)
        twA.figure_slabs(P3A, weeks=list(range(0, HA + 1, 4)), step=12, nsub=3, fluid_ds=5,
                         title=f"Assimilated twin (from visit {ASSIM_VISIT + 1}, week {tA:.0f}): continue vs stop injections"
                         ).write_html(OUT / "slabs_assimilated.html", include_plotlyjs="cdn")
        vA = twA.render_progression(OUT / "progression_assimilated.mp4", P3A, width=2400,
                                    weeks=range(0, HA + 1, VIDEO_EVERY), week_offset=tA, fps=6,
                                    title=f"Assimilated twin from week {tA:.0f}")
        print("video:", vA)

    # Same comparison on every held-out eye (thickness maps only, fast)
    if ASSIM_VISIT and EYE is not None:
        cm = ot._centre_mask(ZM["maps"].shape[2:])
        cst_m = lambda m: m[..., :7, :, :].sum(-3)[..., cm].mean(-1)
        flu_m = lambda m: (m[..., 7, :, :] + m[..., 8, :, :]).mean((-1, -2))
        corr_of = lambda m: m - np.maximum(tw.codec.decode(tw.codec.encode(m[None]))[0], 0)
        rec = []
        for e_ in HOLDOUT:
            g = FEAT[FEAT.eye_uid == e_].sort_values("week"); g = g[g.week - g.week.iloc[0] <= HORIZON]
            if len(g) < ASSIM_VISIT + 2: continue
            wk = g.week.values - g.week.values[0]; maps = eye_maps(g.volume_id)
            inj = wk[g.injection.fillna(1).values > 0] if "injection" in g else wk
            s_ = ot.static_covariates("DME", g.BCVA.values[0], g.arm.iloc[0] if "arm" in g else None)
            tN = wk[ASSIM_VISIT]
            base, _ = ot.simulate(tw.models, tw.codec, maps[0], s_, int(np.ceil(wk[-1])) + 1, inj.tolist(), device=tw.dev)
            rest, _ = ot.simulate(tw.models, tw.codec, maps[ASSIM_VISIT], s_, int(np.ceil(wk[-1] - tN)) + 1,
                                  (inj[inj >= tN - 1e-6] - tN).tolist(), prior_inj=(inj[inj < tN - 1e-6] - tN).tolist(),
                                  device=tw.dev, maps_ss=maps[0])
            for j in range(ASSIM_VISIT + 1, len(g)):
                pr = rest.mean(0)[int(round(wk[j] - tN))] + corr_of(maps[ASSIM_VISIT])
                for name, pm in (("twin_baseline", base.mean(0)[int(round(wk[j]))] + corr_of(maps[0])),
                                 ("twin_restart", pr),
                                 ("twin_assimilated", maps[ASSIM_VISIT] + blend_w(wk[j] - tN) * (pr - maps[ASSIM_VISIT])),
                                 ("last_seen", maps[ASSIM_VISIT])):
                    rec.append(dict(eye=e_, method=name, cst_err=abs(cst_m(pm) - cst_m(maps[j])), fluid_err=abs(flu_m(pm) - flu_m(maps[j]))))
        if rec:
            print(f"all held-out eyes, visits after visit {ASSIM_VISIT + 1} up to week {HORIZON}:")
            print(pd.DataFrame(rec).groupby("method")[["cst_err", "fluid_err"]].mean().round(2))

    # ============================================================================================
    # The sections below were RECONSTRUCTED. The archived Phase-4 notebook is truncated after the
    # held-out-eye table; they are rebuilt from the DigitalTwin API and the saved output files.
    # ============================================================================================
    BASE_SCEN = [s for s in ("actual_schedule", "monthly_anti_VEGF") if s in tw.sim][:1] + ["untreated"]
    PANELS = (["observed"] if EYE is not None else []) + BASE_SCEN
    weeks_4 = sorted(set(range(0, HORIZON + 1, 4)) | {HORIZON})

    # ---- 5. interactive 3D slab blocks + week-by-week video ----
    tw.figure_slabs(PANELS, weeks=weeks_4, step=12, nsub=3, fluid_ds=5).write_html(
        OUT / "digital_twin_slabs_animated.html", include_plotlyjs="cdn")
    for sc_ in BASE_SCEN:
        for style in ("oct", "tinted"):
            tw.figure_slabs([sc_], weeks=[0, HORIZON], style=style,
                            title=f"{sc_.replace('_', ' ')} - week 0 -> {HORIZON} ({style})").write_html(
                OUT / f"slabs_{sc_}_{style}.html", include_plotlyjs="cdn")
    frames_w = list(range(0, HORIZON + 1, VIDEO_EVERY))
    video = tw.render_progression(OUT / "progression_3d.mp4", PANELS, weeks=frames_w, width=2400, fps=6)
    print("video:", video)

    # ---- 6. predicted B-scans (central slice) with the CST curve ----
    mid = tw.vol.shape[0] // 2
    curve = M.set_index(["scenario", "week"])
    titles = ["input scan (week 0)"] + [s.replace("_", " ") for s in BASE_SCEN]
    gif = []
    for w in frames_w:
        fig = plt.figure(figsize=(15, 6.5), dpi=100)
        gs = fig.add_gridspec(2, 3, height_ratios=[3, 1.3])
        ims = [tw.vol[mid]] + [tw.vol[mid] if w == 0 else tw.predicted_bscan(s, w) for s in BASE_SCEN]
        for k, (im, t) in enumerate(zip(ims, titles)):
            a = fig.add_subplot(gs[0, k]); a.imshow(im, cmap="gray", vmin=0, vmax=1); a.axis("off")
            a.set_title(t if k == 0 else f"{t} \u2014 week {w}")
        a = fig.add_subplot(gs[1, :])
        for s in BASE_SCEN:
            a.plot(curve.loc[s].index, curve.loc[s].CST_scan, label=s)
        a.axvline(w, color="k"); a.set_ylabel("CST \u00b5m"); a.legend(fontsize=8, loc="lower left")
        plt.tight_layout(); fig.canvas.draw()
        gif.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()); plt.close(fig)
    imageio.mimsave(OUT / "predicted_bscans.gif", gif, duration=250, loop=0)

    # ---- 7. predicted volumes and OBJ meshes ----
    n_obj = 0
    for sc_ in BASE_SCEN:
        np.save(OUT / f"predicted_volume_{sc_}_wk{HORIZON}.npy", tw.predicted_volume(sc_, HORIZON).astype(np.float16))
        for w in (0, HORIZON):
            n_obj += len(tw.export_obj(OUT / "meshes", sc_, w))
    print(n_obj, "OBJ meshes ->", OUT / "meshes")

    # ---- 8. real follow-up vs twin ----
    if EYE is not None:
        act = M[M.scenario == "actual_schedule"].set_index("week")
        obs = [o for o in tw.obs if 0 < o["week"] <= HORIZON]
        if obs:
            show = [obs[0], obs[len(obs) // 2], obs[-1]]
            fig, ax = plt.subplots(2, len(show), figsize=(20, 6.8), squeeze=False)
            for j, o in enumerate(show):
                w = int(round(o["week"]))
                ax[0, j].imshow(o["vol"][mid], cmap="gray"); ax[0, j].set_title(f"REAL week {w}  |  CST {o['CST']:.0f} \u00b5m")
                ax[1, j].imshow(tw.predicted_bscan("actual_schedule", w), cmap="gray")
                ax[1, j].set_title(f"TWIN week {w}  |  CST {act.loc[w].CST_scan:.0f} \u00b5m (predicted)")
            for a in ax.ravel():
                a.axis("off")
            plt.tight_layout(); plt.savefig(OUT / "validation_real_vs_twin.png", dpi=100); plt.close(fig)
            real = np.array([o["CST"] for o in obs])
            pred = np.array([act.loc[int(round(o["week"]))].CST_scan for o in obs])
            print(f"CST MAE  twin: {np.abs(pred - real).mean():.1f} | LOCF: {np.abs(tw.feat0['CST_seg'] - real).mean():.1f}")

    # ---- 9. report ----
    report = dict(eye=EYE, input_features={k: round(float(v), 3) for k, v in tw.feat0.items()}, horizon_weeks=HORIZON,
                  scenarios={k: r["schedule"] for k, r in tw.sim.items()},
                  change_at_horizon=delta.to_dict("index"), drug_half_life_weeks=float(np.mean(tw.tck["taus"])),
                  caveat="Untreated trajectory is a model-based counterfactual; OLIVES contains no untreated eyes. Research use only.")
    json.dump(report, open(OUT / "twin_report.json", "w"), indent=2, default=float)
    print("all outputs ->", OUT)


if __name__ == "__main__":
    main()
