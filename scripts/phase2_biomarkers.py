#!/usr/bin/env python3
"""Phase 2 - thickness maps and fluid volumes per visit, validation against clinical labels, progression statistics.

    python scripts/phase2_biomarkers.py --labels /data/labels --work outputs

Note: the visit-schedule step and the study-eye filter were restored from the shared library and the saved
outputs (the archived Phase-2 notebook predates them).
"""
import json

from _common import ot, parser, setup

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score


def main():
    p = parser(__doc__)
    p.add_argument("--from-features", action="store_true", help="recompute statistics from work/features_volumes.csv")
    args = p.parse_args()
    WORK = setup(args)

    if args.from_features:        # reuse an earlier features_volumes.csv (statistics only, no segmentation files)
        F = pd.read_csv(ot.artifact("features_volumes.csv"))
        findings = {"validation": {}}
    else:
        VOLS = pd.read_csv(ot.artifact("manifest_volumes.csv"))
        SEGI = pd.read_csv(ot.artifact("seg_index.csv"))
        SEG_DIR = WORK / "seg"
        print(len(VOLS), "volumes;", len(SEGI), "segmented")
        rows, maps, ids = [], [], []
        for _, r in SEGI.iterrows():
            d = ot.load_seg_npz(SEG_DIR / r.seg_file)
            f, g, _ = ot.volume_features(d)
            f.update(volume_id=r.volume_id, seg_conf=r.conf)
            rows.append(f); maps.append(g); ids.append(r.volume_id)
        F = pd.DataFrame(rows).merge(VOLS, on="volume_id", how="left")
        # real visit weeks, injections and trial arm from the TREX-DME workbook (skipped if it is not available)
        xlsx = ot.find_schedule_xlsx()
        if xlsx is not None:
            sched = ot.build_visit_schedule(xlsx)
            sched.to_csv(WORK / "visit_schedule.csv", index=False)
            F = ot.apply_schedule(F, sched)
            print("weeks from:", F.week_source.value_counts().to_dict())
        else:
            print("WARNING: OCT-DME.xlsx not found - weeks are approximate and Phase 3 will assume injections at every visit")
        F = F.sort_values(["eye_uid", "week"]).reset_index(drop=True)
        F["fluid_vol6mm_mm3"] = F.IRF_vol6mm_mm3 + F.SRF_vol6mm_mm3
        MAPS = np.stack(maps).astype(np.float32)
        order = {v: i for i, v in enumerate(ids)}
        MAPS = MAPS[[order[v] for v in F.volume_id]]
        F.to_csv(WORK / "features_volumes.csv", index=False)
        np.savez_compressed(WORK / "feature_maps.npz", maps=MAPS, volume_id=F.volume_id.values, channels=np.array(ot.MAP_CHANNELS))
        print(F.shape, MAPS.shape)
        print(F[["volume_id", "week", "CST_seg", "CST", "IRF_vol_mm3", "SRF_vol_mm3", "BCVA"]].head(10))

    # ---- validation against clinical CST and biomarker labels ----
    findings = {"validation": {}}
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    if "CST" in F and F.CST.notna().sum() > 10:
        m = F[["CST_seg", "CST"]].dropna()
        m = m[(m.CST > 100) & (m.CST < 1200)]
        r, _ = stats.pearsonr(m.CST, m.CST_seg); mae = (m.CST_seg - m.CST).abs().mean()
        slope, icpt = np.polyfit(m.CST_seg, m.CST, 1)
        findings["validation"]["CST"] = dict(pearson_r=float(r), mae_um=float(mae), bias_um=float((m.CST_seg - m.CST).mean()),
                                             calib_slope=float(slope), calib_intercept=float(icpt), n=int(len(m)))
        ax[0].scatter(m.CST, m.CST_seg, s=6, alpha=.4); lim = [m.min().min(), m.max().max()]; ax[0].plot(lim, lim, "k--")
        ax[0].set(xlabel="clinical CST (µm)", ylabel="segmentation CST (µm)", title=f"r={r:.3f}  MAE={mae:.1f} µm")
        mean, diff = (m.CST + m.CST_seg) / 2, m.CST_seg - m.CST
        ax[1].scatter(mean, diff, s=6, alpha=.4); ax[1].axhline(diff.mean(), color="r")
        for s_ in (-1.96, 1.96): ax[1].axhline(diff.mean() + s_ * diff.std(), color="r", ls="--")
        ax[1].set(title="Bland–Altman", xlabel="mean CST", ylabel="seg − clinical")
        print("CST validation:", findings["validation"]["CST"])
        if abs(slope - 1) > 0.1:
            print(f"!! calibration slope {slope:.2f}: check CFG['AXIAL_UM'] / LATERAL_MM or Phase-1 quality")

    from sklearn.metrics import roc_auc_score
    aucs = {}
    for lab_col, feat in [("IRF", "IRF_vol6mm_mm3"), ("SRF", "SRF_vol6mm_mm3"), ("DRT_ME", "CST_seg")]:
        if lab_col in F and F[lab_col].notna().sum() > 10 and F[lab_col].dropna().nunique() == 2:
            m = F[[lab_col, feat]].dropna()
            aucs[lab_col] = float(roc_auc_score(m[lab_col] > 0, m[feat]))
    findings["validation"]["biomarker_auroc"] = aucs
    ax[2].bar(list(aucs), list(aucs.values())); ax[2].set_ylim(0.5, 1); ax[2].set_title("AUROC: seg feature vs OLIVES biomarker label")
    plt.tight_layout(); plt.savefig(WORK / "validation.png", dpi=110); plt.close("all")
    print("biomarker AUROC:", aucs)

    # progression statistics describe the treated study eyes only (fellow eyes have no labels / unknown treatment)
    if "study_eye" in F:
        F = F[F.study_eye.astype(bool)].copy()

    import statsmodels.formula.api as smf
    FEATS = [f"{l}_C" for l in ot.LAYERS] + [f"{l}_I" for l in ot.LAYERS] + \
            ["TOTAL_C", "TOTAL_I", "TOTAL_O", "IRF_vol6mm_mm3", "fluid_vol6mm_mm3"] + (["BCVA"] if "BCVA" in F else [])
    F["lt"] = np.log1p(F.week)
    F["early"] = np.minimum(F.week, 12); F["late"] = np.maximum(F.week - 12, 0)
    res = []
    for feat in FEATS:
        d = F[["eye_uid", "week", "lt", "early", "late", feat]].dropna().rename(columns={feat: "y"})
        if d.eye_uid.nunique() < 5: continue
        base = d.sort_values("week").groupby("eye_uid").y.first()
        row = dict(feature=feat, baseline_median=float(base.median()))
        try:
            m1 = smf.mixedlm("y ~ lt", d, groups=d["eye_uid"]).fit(reml=False)
            row.update(coef_logweek=float(m1.params["lt"]), p_logweek=float(m1.pvalues["lt"]))
            m2 = smf.mixedlm("y ~ early + late", d, groups=d["eye_uid"]).fit(reml=False)
            row.update(slope_early_per_wk=float(m2.params["early"]), slope_late_per_wk=float(m2.params["late"]),
                       p_early=float(m2.pvalues["early"]), p_late=float(m2.pvalues["late"]))
        except Exception as e:
            print(feat, "mixedlm failed:", e)
        for wk in (12, 52):
            ch = []
            for e, g in d.groupby("eye_uid"):
                if g.week.max() >= wk:
                    ch.append(np.interp(wk, g.week, g.y) - g.y.iloc[0])
            row[f"median_change_wk{wk}"] = float(np.median(ch)) if ch else np.nan
            row[f"pct_change_wk{wk}"] = 100 * row[f"median_change_wk{wk}"] / (abs(row["baseline_median"]) + 1e-6)
        res.append(row)
    TRAJ = pd.DataFrame(res)
    def direction(r):
        if r.get("p_logweek", 1) > 0.05: return "no significant change"
        return ("decreases" if r.coef_logweek < 0 else "increases") + \
               (", mostly early" if abs(r.get("slope_early_per_wk", 0)) > 3 * abs(r.get("slope_late_per_wk", 0)) else ", gradual")
    TRAJ["direction"] = TRAJ.apply(direction, axis=1)
    TRAJ.to_csv(WORK / "trajectory_stats.csv", index=False)
    pd.set_option("display.width", 200)
    print(TRAJ[["feature", "baseline_median", "median_change_wk12", "median_change_wk52", "pct_change_wk52", "coef_logweek", "p_logweek", "direction"]].round(3))

    # % change heatmap: layer × ETDRS region at week 52 (or last visit)
    reg = ["C", "I", "O"]
    H = np.full((len(ot.LAYERS) + 3, 3), np.nan)
    names = ot.LAYERS + ["TOTAL", "IRF", "SRF"]
    for i, l in enumerate(names):
        for j, rg in enumerate(reg):
            col = f"{l}_{rg}"
            if col not in F: continue
            ch = []
            for e, g in F.groupby("eye_uid"):
                g = g.dropna(subset=[col])
                if len(g) >= 2:
                    y = np.interp(min(52, g.week.max()), g.week, g[col]); ch.append(y - g[col].iloc[0])
            H[i, j] = np.median(ch)
    fig, ax = plt.subplots(figsize=(6, 6))
    v = np.nanmax(np.abs(H[:len(ot.LAYERS) + 1]))
    im = ax.imshow(H, cmap="RdBu_r", vmin=-v, vmax=v); plt.colorbar(im, label="median change (µm) to wk 52 / last visit")
    ax.set_xticks(range(3)); ax.set_xticklabels(["centre", "inner ring", "outer ring"]); ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    for i in range(H.shape[0]):
        for j in range(3):
            if np.isfinite(H[i, j]): ax.text(j, i, f"{H[i, j]:.1f}", ha="center", va="center", fontsize=8)
    plt.title("Where does the retina change under treatment?"); plt.tight_layout(); plt.savefig(WORK / "change_heatmap.png", dpi=110); plt.close("all")

    # spaghetti plots of key features
    key = ["TOTAL_C", "INL_C", "ONL+IS_C", "OPL_C", "IRF_vol6mm_mm3", "SRF_vol6mm_mm3"] + (["BCVA"] if "BCVA" in F else [])
    fig, ax = plt.subplots(1, len(key), figsize=(4 * len(key), 3.6))
    for a, k in zip(ax, key):
        for e, g in F.groupby("eye_uid"):
            a.plot(g.week, g[k], color="grey", alpha=.25, lw=.8)
        b = F.groupby(pd.cut(F.week, [-1, 2, 8, 16, 30, 52, 80, 200]))[k].median()
        a.plot([0, 5, 12, 23, 41, 66, 140][:len(b)], b.values, "r-o", lw=2)
        a.set_title(k); a.set_xlabel("week")
    plt.tight_layout(); plt.savefig(WORK / "trajectories.png", dpi=110); plt.close("all")

    corr = {}
    if "BCVA" in F:
        D = []
        for e, g in F.groupby("eye_uid"):
            g = g.dropna(subset=["BCVA"])
            if len(g) >= 2:
                D.append({k: g[k].iloc[-1] - g[k].iloc[0] for k in FEATS if k in g})
        D = pd.DataFrame(D)
        for k in FEATS:
            if k != "BCVA" and k in D and D[k].notna().sum() > 8:
                rho, p = stats.spearmanr(D[k], D["BCVA"], nan_policy="omit"); corr[k] = dict(rho=float(rho), p=float(p))
        C = pd.DataFrame(corr).T.sort_values("rho"); print(C.round(3).head(12))

    from sklearn.cluster import KMeans
    grid = np.array([0, 4, 8, 12, 24, 36, 52])
    curves, eyes = [], []
    for e, g in F.groupby("eye_uid"):
        if g.week.max() >= 24 and len(g) >= 3:
            curves.append(np.interp(grid, g.week, g.fluid_vol_mm3, right=np.nan)); eyes.append(e)
    curves = np.array(curves)
    pheno = {}
    if len(curves) >= 9:
        Xc = np.nan_to_num(curves / (curves[:, :1] + 1e-3), nan=1.0)
        km = KMeans(3, n_init=20, random_state=0).fit(np.clip(Xc, 0, 3))
        fig, ax = plt.subplots(figsize=(7, 4))
        for c in range(3):
            mm = np.nanmedian(curves[km.labels_ == c], 0)
            ax.plot(grid, mm, "-o", label=f"cluster {c} (n={(km.labels_ == c).sum()})")
            pheno[f"cluster_{c}"] = dict(n=int((km.labels_ == c).sum()), median_curve_mm3=dict(zip(grid.tolist(), np.round(mm, 4).tolist())))
        ax.set(xlabel="week", ylabel="fluid volume (mm³, 6 mm)", title="Response phenotypes"); ax.legend(); plt.close("all")
        pd.DataFrame({"eye_uid": eyes, "phenotype": km.labels_}).to_csv(WORK / "phenotypes.csv", index=False)

    gap, dfluid, dcst = [], [], []
    for e, g in F.groupby("eye_uid"):
        g = g.sort_values("week")
        for a, b in zip(g.iloc[:-1].itertuples(), g.iloc[1:].itertuples()):
            if a.week >= 8:                                # skip the loading phase
                gap.append(b.week - a.week); dfluid.append(b.fluid_vol_mm3 - a.fluid_vol_mm3); dcst.append(b.CST_seg - a.CST_seg)
    gap, dfluid, dcst = map(np.array, (gap, dfluid, dcst))
    rebound = {}
    if len(gap) > 10:
        rho, p = stats.spearmanr(gap, dcst); rho2, p2 = stats.spearmanr(gap, dfluid)
        rebound = dict(n_intervals=int(len(gap)), spearman_gap_vs_dCST=float(rho), p=float(p), spearman_gap_vs_dFluid=float(rho2), p_fluid=float(p2))
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        ax[0].scatter(gap + np.random.uniform(-.3, .3, len(gap)), dcst, s=8, alpha=.4); ax[0].axhline(0, color="k")
        ax[0].set(xlabel="weeks since previous visit/injection", ylabel="Δ CST (µm)", title=f"ρ={rho:.2f} p={p:.3g}")
        ax[1].scatter(gap + np.random.uniform(-.3, .3, len(gap)), dfluid, s=8, alpha=.4); ax[1].axhline(0, color="k")
        ax[1].set(xlabel="weeks since previous visit/injection", ylabel="Δ fluid (mm³)", title=f"ρ={rho2:.2f} p={p2:.3g}")
        plt.close("all")
    print("rebound:", rebound)

    def tidy(x):
        return json.loads(pd.Series([x]).to_json(orient="records"))[0]
    findings.update(
        n_volumes=int(len(F)), n_eyes=int(F.eye_uid.nunique()),
        trajectory=TRAJ.set_index("feature")[["baseline_median", "median_change_wk12", "median_change_wk52", "pct_change_wk52", "direction"]].round(3).to_dict("index"),
        structure_function=corr, phenotypes=pheno, rebound=rebound,
    )
    json.dump(tidy(findings), open(WORK / "findings.json", "w"), indent=2)
    print(json.dumps(tidy(findings)["trajectory"], indent=1)[:3000])


if __name__ == "__main__":
    main()
