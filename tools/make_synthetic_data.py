#!/usr/bin/env python3
"""Write a tiny FAKE dataset with the same folder layout as OLIVES TREX-DME, the trial workbook and Duke DME.

It exists only to check that the pipeline runs end to end. Nothing computed from it means anything.

    python tools/make_synthetic_data.py --out smoke
"""
import argparse
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import scipy.io as sio

H = 496
THICK = np.array([22, 55, 34, 26, 62, 26, 24], float)      # NFL .. RPE, pixels
LEVEL = [0.62, 0.45, 0.28, 0.50, 0.22, 0.75, 0.90]


def bscan(W, rng, oedema, pos):
    """One layered B-scan. oedema in [0,1] thickens the middle layers and adds cysts; pos in [-1,1] across the volume."""
    x = np.linspace(-1, 1, W)
    ilm = 150 + 14 * x ** 2 + 3 * np.sin(3 * x) + rng.uniform(-2, 2)
    swell = oedema * np.exp(-(x ** 2 + pos ** 2) / 0.35)
    th = np.tile(THICK[:, None], (1, W))
    th[0:2] *= 1 - 0.7 * np.exp(-(x ** 2 + pos ** 2) / 0.04)          # foveal pit
    th[2:5] *= 1 + 0.9 * swell
    bnd = np.vstack([ilm, ilm + np.cumsum(th, 0)])
    yy = np.arange(H)[:, None]
    img = np.full((H, W), 0.08)
    for k, lv in enumerate(LEVEL):
        img[(yy >= bnd[k]) & (yy < bnd[k + 1])] = lv
    img[(yy >= bnd[-1]) & (yy < bnd[-1] + 60)] = 0.42
    img[yy > bnd[-1] + 60] = 0.18
    fluid = np.zeros((H, W), np.uint8)
    if oedema > 0.15 and abs(pos) < 0.6:
        for cx in (-0.25, 0.05, 0.3):
            col = int((cx + 1) / 2 * (W - 1))
            cy = int((bnd[2, col] + bnd[4, col]) / 2)
            cv2.ellipse(fluid, (col, cy), (max(2, int(W * 0.09 * oedema)), max(2, int(26 * oedema))), 0, 0, 360, 1, -1)
        img[fluid > 0] = 0.1
    img = img * rng.gamma(20, 1 / 20, img.shape)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8), bnd.astype(np.float32), fluid


def make_duke(out, W, rng):
    d = out / "duke"; d.mkdir(parents=True, exist_ok=True)
    for s in range(1, 5):
        scans = [bscan(W, rng, rng.uniform(0, 1), rng.uniform(-0.8, 0.8)) for _ in range(12)]
        imgs = np.stack([a for a, _, _ in scans], -1)
        lay = np.stack([b for _, b, _ in scans], -1)
        fl = np.stack([c for _, _, c in scans], -1)
        sio.savemat(d / f"Subject_{s:02d}.mat", dict(images=imgs, manualLayers1=lay, manualFluid1=fl), do_compression=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--patients", type=int, default=15)
    p.add_argument("--visits", type=int, default=8)
    p.add_argument("--width", type=int, default=128)
    args = p.parse_args()
    out, W, rng = Path(args.out), args.width, np.random.default_rng(0)
    make_duke(out, W, rng)

    arms = [("Monthly", "M"), ("TREX", "T"), ("GILA", "G")]
    labels, sheets, vision = [], {s: [] for s, _ in arms}, {"TREX Vision": [], "GILA Vision": []}
    for i in range(args.patients):
        sheet, arm = arms[i % 3]
        sid = f"{201 + i:04d}{'GMT'[i % 3]}OD"
        severity, speed, v0 = rng.uniform(0.5, 1.0), rng.uniform(4, 16), int(rng.integers(45, 70))
        row, seen = [sid], []
        gap = 4 if arm == "M" else 6
        for v in range(1, args.visits + 1):
            week = (v - 1) * gap
            oed = float(np.clip(severity * (0.25 + 0.75 * np.exp(-week / speed)) + rng.normal(0, 0.03), 0, 1))
            vdir = out / "OLIVES" / "TREX_DME" / "TREX DME" / sheet / sid / f"V{v}" / "OD"
            vdir.mkdir(parents=True, exist_ok=True)
            cst = 270 + 250 * oed
            etdrs = int(round(v0 + 18 * (severity - oed) + rng.normal(0, 1)))
            # 7 distinct slices per volume; the other 42 are hard links, so the fake set stays small
            keys = []
            for k in range(7):
                img, _, _ = bscan(W, rng, oed, (k - 3) / 3)
                f = vdir / f"{k * 7 + 4}.png"
                cv2.imwrite(str(f), img); keys.append(f)
            for n in range(1, 50):
                f = vdir / f"{n}.png"
                if not f.exists():
                    try:
                        os.link(keys[(n - 1) // 7], f)
                    except OSError:
                        shutil.copy(keys[(n - 1) // 7], f)
                labels.append(dict(path=f.relative_to(out / "OLIVES").as_posix(), BCVA=etdrs, CST=round(cst),
                                   IRF=int(oed > 0.3), SRF=int(oed > 0.7)))
            row += [f"date{v}", week, etdrs, "20/40", round(cst)]
            seen.append((week, etdrs))
        sheets[sheet].append(row)
        if arm != "M":
            vr = ["Week 0", seen[0][1]]
            for w, e in seen[1:]:
                vr += [w, e]
            vision["TREX Vision" if arm == "T" else "GILA Vision"].append(vr)

    ld = out / "labels"; ld.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(labels).to_csv(ld / "clinical_labels.csv", index=False)
    top = [None] + sum([[v, None, None, None, None] for v in range(1, args.visits + 1)], [])
    head = ["StudyID"] + ["VisitDate", "Week", "ETDRS", "Snellen", "OCT"] * args.visits
    with pd.ExcelWriter(ld / "OCT-DME.xlsx") as xl:
        for sheet, rows in sheets.items():
            pd.DataFrame([top, head] + rows).to_excel(xl, sheet_name=sheet, header=False, index=False)
        for sheet, rows in vision.items():
            pd.DataFrame([["visit", "etdrs"]] + rows).to_excel(xl, sheet_name=sheet, header=False, index=False)
    print(f"synthetic data written to {out}/ (OLIVES/, labels/, duke/)")


if __name__ == "__main__":
    main()
