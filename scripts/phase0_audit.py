#!/usr/bin/env python3
"""Phase 0 - data audit: index every B-scan, join clinical / biomarker labels, write the two manifests.

    python scripts/phase0_audit.py --olives /data/OLIVES --labels /data/labels --work outputs
"""
import json
import os
from collections import Counter

from _common import ot, parser, setup

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    p = parser(__doc__)
    p.add_argument("--disease", choices=["DME", "DR", "BOTH"], default="DME")
    args = p.parse_args()
    WORK = setup(args)
    ot.CFG["DISEASE"] = args.disease
    OLIVES = ot.PATHS.olives
    LABELS = ot.PATHS.labels if ot.PATHS.labels.exists() else None
    if not OLIVES.exists():
        raise SystemExit(f"OLIVES folder not found: {OLIVES}")

    images, table_files = [], []
    for r, dirs, files in os.walk(OLIVES):
        for f in files:
            fl = f.lower()
            if fl.endswith(ot.IMG_EXT):
                images.append(os.path.join(r, f))
            elif fl.endswith((".csv", ".xlsx", ".xls")):
                table_files.append(os.path.join(r, f))
    print(f"{len(images):,} images, {len(table_files)} label tables inside OLIVES")
    print("example paths:")
    for p in images[:3] + images[len(images)//2:len(images)//2 + 3]:
        print("  ", p)

    img = pd.DataFrame([ot.parse_image_path(p, OLIVES) for p in images])
    img["key"] = img["rel"].map(ot.path_key)
    print(img.cohort.value_counts(), "\n")
    print(img.eye.value_counts(), "\n")
    print("visit tokens (top 25):", Counter(img.visit_token).most_common(25))
    img.head()

    # image sizes / bit depth on a sample
    import cv2
    sz = Counter()
    for p in img.sample(min(200, len(img)), random_state=0).path:
        im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        sz[(im.shape, str(im.dtype))] += 1
    print(sz.most_common(5))

    tables = ot.load_label_tables(*( [LABELS] if LABELS else [] ))
    for f in table_files:
        try:
            tables[f] = pd.read_csv(f, low_memory=False) if f.lower().endswith(".csv") else pd.read_excel(f)
        except Exception as e:
            print("skip", f, e)

    std = {}
    for name, df in tables.items():
        s, mapping = ot.standardize_labels(df)
        print(f"\n=== {name}  shape={df.shape}")
        print("columns:", list(df.columns)[:40])
        print("mapped :", mapping)
        if "key" in s:
            hit = s["key"].isin(set(img["key"])).mean()
            print(f"path join rate (depth 4): {hit:.1%}")
            if hit < 0.5:   # retry with shallower keys
                for d in (3, 2):
                    k1 = s["path"].map(lambda p: ot.path_key(p, d)); k2 = set(img["rel"].map(lambda p: ot.path_key(p, d)))
                    r = k1.isin(k2).mean()
                    print(f"  depth {d}: {r:.1%}")
                    if r > hit:
                        s["key"] = k1; hit = r; s.attrs["depth"] = d
        std[name] = s

    lab = img.copy()
    for name, s in sorted(std.items(), key=lambda kv: -kv[1].shape[1]):
        if "key" not in s:
            print("no path column -> not joinable by path:", name); continue
        d = s.attrs.get("depth", 4)
        k = lab["rel"].map(lambda p: ot.path_key(p, d))
        s = s.drop_duplicates("key").set_index("key")
        for col in s.columns:
            if col in ("path",):
                continue
            vals = k.map(s[col])
            if col in lab:
                lab[col] = lab[col].where(lab[col].notna(), vals)
            else:
                lab[col] = vals
    label_cols = [c for c in lab.columns if c in ["BCVA", "CST", "week", "injection", "patient_id", "eye_id"] + list(ot.BIOMARKER_PATTERNS)]
    print("label coverage on images:")
    print(lab[label_cols].notna().mean().round(3).sort_values(ascending=False))

    lab["eye_uid"] = lab.cohort + "/" + lab.patient.astype(str) + "/" + lab.eye
    lab["volume_id"] = lab.eye_uid + "/" + lab.visit_token.astype(str)

    def to_num(x):
        return pd.to_numeric(pd.Series(x).astype(str).str.extract(r"(-?\d+\.?\d*)")[0], errors="coerce")

    agg = dict(n_slices=("path", "size"), cohort=("cohort", "first"), eye_uid=("eye_uid", "first"),
               patient=("patient", "first"), eye=("eye", "first"), visit_token=("visit_token", "first"),
               visit_num=("visit_num", "first"), week_from_path=("week_from_path", "first"))
    for c in ["BCVA", "CST"]:
        if c in lab: lab[c] = pd.to_numeric(lab[c], errors="coerce"); agg[c] = (c, "median")
    if "week" in lab:
        lab["week_label"] = to_num(lab["week"]).values; agg["week_label"] = ("week_label", "median")
    if "injection" in lab:
        lab["injection_num"] = to_num(lab["injection"]).values; agg["injection"] = ("injection_num", "max")
    for b in ot.BIOMARKER_PATTERNS:
        if b in lab:
            lab[b] = pd.to_numeric(lab[b], errors="coerce"); agg[b] = (b, "max")
    vol = lab.groupby("volume_id").agg(**agg).reset_index()

    if "week_label" in vol and vol.week_label.notna().mean() > 0.5:
        vol["week"], vol["week_source"] = vol.week_label, "label"
    else:
        vol["week"], vol["week_source"] = vol.week_from_path, "path"
    miss = vol.week.isna()
    vol.loc[miss, "week"] = (vol.loc[miss, "visit_num"] - 1).clip(lower=0) * ot.CFG["DEFAULT_VISIT_INTERVAL_WK"]
    vol.loc[miss, "week_source"] = "approx_visit_index"
    # re-base each eye so its first available visit is week 0
    vol["week"] = vol.week - vol.groupby("eye_uid").week.transform("min")
    vol = vol.sort_values(["eye_uid", "week"]).reset_index(drop=True)
    vol["visit_idx"] = vol.groupby("eye_uid").cumcount()
    print(vol.week_source.value_counts())
    print(vol.n_slices.describe())
    vol.head()

    def summarise(v):
        e = v.groupby("eye_uid").agg(n_vis=("week", "size"), span=("week", "max"))
        return pd.Series({"volumes": len(v), "eyes": len(e), "patients": v.patient.nunique(),
                          "median visits/eye": e.n_vis.median(), "median follow-up (wk)": e.span.median(),
                          "eyes with >=3 visits": int((e.n_vis >= 3).sum()),
                          "volumes w/ >=40 slices": int((v.n_slices >= ot.CFG["MIN_SLICES"]).sum()),
                          "CST available": v.CST.notna().mean() if "CST" in v else 0,
                          "BCVA available": v.BCVA.notna().mean() if "BCVA" in v else 0})
    print(vol.groupby("cohort").apply(summarise).T)

    fig, ax = plt.subplots(1, 3, figsize=(17, 4))
    for coh, v in vol.groupby("cohort"):
        v.groupby("eye_uid").size().plot.hist(ax=ax[0], alpha=.5, bins=20, label=coh)
        if "CST" in v:
            for _, e in v.groupby("eye_uid"):
                ax[1].plot(e.week, e.CST, alpha=.3, color="C0" if coh == "DME" else "C1")
        if "BCVA" in v:
            for _, e in v.groupby("eye_uid"):
                ax[2].plot(e.week, e.BCVA, alpha=.3, color="C0" if coh == "DME" else "C1")
    ax[0].set_title("visits per eye"); ax[0].legend()
    ax[1].set_title("clinical CST (µm) — blue DME, orange DR"); ax[1].set_xlabel("week")
    ax[2].set_title("BCVA (letters)"); ax[2].set_xlabel("week")
    plt.tight_layout(); plt.savefig(WORK / "audit_trajectories.png", dpi=110); plt.close("all")

    D = ot.CFG["DISEASE"]
    keep = vol[(vol.n_slices >= ot.CFG["MIN_SLICES"])]
    if D != "BOTH":
        if (keep.cohort == D).any():
            keep = keep[keep.cohort == D]
        else:
            print(f"WARNING: no volumes tagged {D}; cohort parsing failed -> keeping all. Check paths above.")
    keep = keep.reset_index(drop=True)
    lab_keep = lab[lab.volume_id.isin(keep.volume_id)]
    lab_keep.to_csv(WORK / "manifest_images.csv", index=False)
    keep.to_csv(WORK / "manifest_volumes.csv", index=False)
    print(f"saved {len(keep)} volumes / {keep.eye_uid.nunique()} eyes / {len(lab_keep):,} B-scans for DISEASE={D}")

    report = {
        "disease": D, "volumes": int(len(keep)), "eyes": int(keep.eye_uid.nunique()),
        "bscans": int(len(lab_keep)), "week_source": keep.week_source.value_counts().to_dict(),
        "has_injection_column": bool("injection" in keep and keep.injection.notna().any()),
        "label_coverage": lab_keep[[c for c in label_cols if c in lab_keep]].notna().mean().round(3).to_dict(),
    }
    json.dump(report, open(WORK / "audit_report.json", "w"), indent=2, default=str)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
