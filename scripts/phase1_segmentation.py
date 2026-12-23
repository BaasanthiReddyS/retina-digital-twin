#!/usr/bin/env python3
"""Phase 1 - layer + fluid segmentation: train on Duke DME, self-train on OLIVES, segment every volume.

    python scripts/phase1_segmentation.py --olives /data/OLIVES --duke /data/duke --work outputs

Without --duke the Chiu et al. 2015 archive is downloaded from the authors' page. GPU strongly recommended
(about 8 min training + 95 min inference on a Tesla T4).
"""
import json
import math
import time
import urllib.request
import zipfile
from pathlib import Path

from _common import ot, parser, setup

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


DEV = "cuda" if torch.cuda.is_available() else "cpu"
BATCH, CROP_W = 8, 256

def find_duke(WORK, duke_dir=None):
    mats = []
    if duke_dir and Path(duke_dir).exists():
        mats += [f for f in Path(duke_dir).rglob("*.mat") if "subject" in f.name.lower()]
    dd = WORK / "duke"
    mats += list(dd.rglob("Subject*.mat")) if dd.exists() else []
    if mats:
        return sorted(set(mats))
    dd.mkdir(exist_ok=True)
    for url in ["https://people.duke.edu/~sf59/Datasets/2015_BOE_Chiu2.zip",     # 178 MB, verified 2026-12
                "http://www.duke.edu/~sf59/Datasets/2015_BOE_Chiu2.zip"]:
        try:
            print("downloading", url)
            urllib.request.urlretrieve(url, dd / "duke.zip")
            zipfile.ZipFile(dd / "duke.zip").extractall(dd)
            mats = sorted(dd.rglob("*.mat"))
            if mats:
                return mats
        except Exception as e:
            print("  failed:", e)
    return []

def load_mat(fp):
    try:
        import scipy.io as sio
        d = sio.loadmat(fp)
        return {k: v for k, v in d.items() if not k.startswith("__")}
    except NotImplementedError:          # MATLAB v7.3 -> HDF5
        import h5py
        with h5py.File(fp, "r") as f:
            return {k: np.array(f[k]).T for k in f.keys() if not k.startswith("#")}

def norm_img(a):
    a = a.astype(np.float32); lo, hi = np.percentile(a, (0.5, 99.8))
    return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)

def duke_pairs(fp):
    d = load_mat(fp)
    imgs = d["images"]                                   # (496, 768, 61)
    pairs = []
    for ann in ("1", "2"):
        L, Fl = d.get("manualLayers" + ann), d.get("manualFluid" + ann)
        if L is None:
            continue
        for s in range(L.shape[2]):
            lay = L[:, :, s].astype(np.float32)
            if np.isfinite(lay).sum() < 100 or np.nanmax(lay) <= 0:
                continue
            lay[lay <= 0] = np.nan                        # 0 = not traced
            fl = np.nan_to_num(Fl[:, :, s]) > 0 if Fl is not None else None
            img = norm_img(imgs[:, :, s])
            img, sc = ot.to_canvas(img)
            m = ot.boundaries_to_mask(lay - 1 if np.nanmin(lay) >= 1 else lay, img.shape[0] if sc == 1 else imgs.shape[0], fl)
            if sc != 1:
                m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            pairs.append((img, m, fp.stem, ann))
    return pairs

NORM_FRAC = np.array([0.10, 0.25, 0.12, 0.10, 0.28, 0.08, 0.07])   # NFL..RPE share of ILM→BM thickness

def dp_path(cost, max_jump=2):
    H, W = cost.shape
    acc = cost.copy(); back = np.zeros((H, W), np.int16)
    for x in range(1, W):
        prev = acc[:, x - 1]
        cand = np.stack([np.roll(prev, s) if s else prev for s in range(-max_jump, max_jump + 1)])
        for i, s in enumerate(range(-max_jump, max_jump + 1)):
            if s > 0: cand[i, :s] = np.inf
            elif s < 0: cand[i, s:] = np.inf
        j = cand.argmin(0); acc[:, x] += cand[j, np.arange(H)]; back[:, x] = np.arange(H) - (j - max_jump)
    path = np.zeros(W, int); path[-1] = acc[:, -1].argmin()
    for x in range(W - 1, 0, -1):
        path[x - 1] = back[path[x], x]
    return path

def classical_labels(img):
    H, W = img.shape
    sm = cv2.GaussianBlur(img, (0, 0), 3)
    gy = np.diff(sm, axis=0, prepend=sm[:1])
    ilm = dp_path(-gy * (np.arange(H)[:, None] < H * 0.8))
    yy = np.arange(H)[:, None]
    rpe_cost = -sm.copy(); rpe_cost[yy < ilm[None, :] + 40] = 1
    rpe = dp_path(rpe_cost)
    bm = np.minimum(rpe + 12, H - 1)
    tot = (bm - ilm).astype(np.float32)
    cum = np.concatenate([[0], np.cumsum(NORM_FRAC)])
    bnd = ilm[None, :] + cum[:, None] * tot[None, :]          # (8, W)
    inside = (yy > ilm + 10) & (yy < rpe - 5)
    fl = inside & (sm < np.percentile(sm[inside], 8)) if inside.any() else None
    return ot.boundaries_to_mask(bnd, H, fl)

def augment(img, mask, rng, crop_w):
    H, W = img.shape
    valid = np.where((mask != ot.IGNORE).any(0))[0]
    lo = max(0, (valid.min() if len(valid) else 0) - crop_w // 4)
    hi = min(W - crop_w, (valid.max() if len(valid) else W) - 3 * crop_w // 4)
    x0 = int(rng.integers(lo, max(lo + 1, hi + 1))) if W > crop_w else 0
    img, mask = img[:, x0:x0 + crop_w], mask[:, x0:x0 + crop_w]
    if img.shape[1] < crop_w:
        pw = crop_w - img.shape[1]
        img = np.pad(img, ((0, 0), (0, pw))); mask = np.pad(mask, ((0, 0), (0, pw)), constant_values=ot.IGNORE)
    if rng.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    s, ang, ty = rng.uniform(0.8, 1.25), rng.uniform(-8, 8), rng.uniform(-40, 40)
    M = cv2.getRotationMatrix2D((crop_w / 2, H / 2), ang, s); M[1, 2] += ty
    img = cv2.warpAffine(np.ascontiguousarray(img), M, (crop_w, H), flags=cv2.INTER_LINEAR, borderValue=0)
    mask = cv2.warpAffine(np.ascontiguousarray(mask), M, (crop_w, H), flags=cv2.INTER_NEAREST, borderValue=ot.IGNORE)
    img = np.clip(img, 0, 1) ** rng.uniform(0.7, 1.5)
    img = img * rng.uniform(0.8, 1.2) + rng.uniform(-0.1, 0.1)
    if rng.random() < 0.7:                                     # speckle
        k = rng.uniform(4, 20); img = img * rng.gamma(k, 1 / k, img.shape)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), rng.uniform(0.5, 1.5))
    if rng.random() < 0.3:                                     # resolution change
        f = rng.uniform(0.5, 0.9)
        img = cv2.resize(cv2.resize(img.astype(np.float32), None, fx=f, fy=f), (crop_w, H))
    img = img + rng.normal(0, rng.uniform(0, 0.05), img.shape)
    return np.clip(img, 0, 1).astype(np.float32), mask

class PairDS(torch.utils.data.Dataset):
    def __init__(self, pairs, n, seed=0, crop_w=CROP_W):
        self.p, self.n, self.seed, self.crop_w = pairs, n, seed, crop_w
    def __len__(self): return self.n
    def __getitem__(self, i):
        rng = np.random.default_rng(self.seed * 100003 + i)          # deterministic per sample
        img, m = self.p[rng.integers(len(self.p))][:2]
        a, b = augment(img, m, rng, self.crop_w)
        return torch.from_numpy(a)[None], torch.from_numpy(b.astype(np.int64))

CLS_W = torch.tensor([0.5, 1, 1, 1.2, 1.5, 1, 1.5, 1.5, 0.5, 3.0], device=DEV)

def seg_loss(logits, y):
    ce = F.cross_entropy(logits, y, weight=CLS_W, ignore_index=ot.IGNORE)
    valid = (y != ot.IGNORE)
    p = logits.float().softmax(1)
    oh = F.one_hot(torch.where(valid, y, 0), ot.N_CLASSES).permute(0, 3, 1, 2).float()
    v = valid[:, None].float()
    inter = (p * oh * v).sum((0, 2, 3)); den = ((p + oh) * v).sum((0, 2, 3))
    dice = 1 - ((2 * inter + 1) / (den + 1))
    present = oh.sum((0, 2, 3)) > 0
    return ce + dice[present].mean()

def evaluate(model, pairs):
    dices, maes = [], []
    for img, m, *_ in pairs:
        pr = ot.predict_probs(model, img[None], DEV, tta=False)[0].argmax(0)
        valid = m != ot.IGNORE
        d = []
        for c in range(ot.N_CLASSES):
            g, q = (m == c) & valid, (pr == c) & valid
            d.append(np.nan if g.sum() == 0 else 2 * (g & q).sum() / (g.sum() + q.sum()))
        dices.append(d)
        bg, _, _ = ot.mask_to_boundaries(np.where(valid, m, 0), smooth=0)
        bp, _, _ = ot.mask_to_boundaries(pr)
        cols = valid.all(0)
        if cols.any():
            maes.append(np.abs(bg[:, cols] - bp[:, cols]).mean(1))
    dices = np.nanmean(np.array(dices, float), 0)
    return dices, (np.mean(maes, 0) if maes else np.full(8, np.nan))

def train(model, pairs_a, steps, lr, pairs_b=None):
    ds = PairDS(pairs_a, steps * BATCH // (2 if pairs_b else 1))
    dls = [torch.utils.data.DataLoader(ds, BATCH // (2 if pairs_b else 1), num_workers=2, drop_last=True)]
    if pairs_b:
        dls.append(torch.utils.data.DataLoader(PairDS(pairs_b, steps * BATCH // 2, 1), BATCH // 2, num_workers=2, drop_last=True))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=DEV == "cuda")
    model.train(); hist = []
    for it, batches in enumerate(zip(*dls)):
        x = torch.cat([b[0] for b in batches]).to(DEV); y = torch.cat([b[1] for b in batches]).to(DEV)
        with torch.autocast("cuda", enabled=DEV == "cuda"):
            loss = seg_loss(model(x), y)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        hist.append(loss.item())
        if it % 250 == 0:
            print(f"step {it:5d}  loss {np.mean(hist[-250:]):.4f}")
        if it + 1 >= steps:
            break
    return hist

def overlay(ax, img, bnd, irf=None, srf=None, title=""):
    ax.imshow(img, cmap="gray")
    for k in range(8):
        ax.plot(bnd[k], lw=0.8, label=ot.BOUNDARIES[k])
    if irf is not None:
        ax.imshow(np.ma.masked_where(~irf, irf), cmap="autumn", alpha=.6)
    if srf is not None:
        ax.imshow(np.ma.masked_where(~srf, srf), cmap="cool", alpha=.6)
    ax.set_title(title); ax.axis("off")

class VolDS(torch.utils.data.Dataset):
    def __init__(self, ids, groups): self.ids, self.groups = ids, groups
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        v = self.ids[i]; vol, sc = ot.load_volume(self.groups[v]); return v, vol, sc

def keep_numpy(x):          # stop the DataLoader from converting arrays to tensors
    return x


def main():
    global BATCH, CROP_W
    p = parser(__doc__)
    p.add_argument("--duke", default=None, help="folder with Duke DME Subject_*.mat files")
    p.add_argument("--train-steps", type=int, default=3000)
    p.add_argument("--ft-steps", type=int, default=1500, help="self-training fine-tune steps")
    p.add_argument("--n-pseudo", type=int, default=1200, help="OLIVES B-scans considered for pseudo-labels")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--crop-w", type=int, default=256)
    p.add_argument("--encoder", default="resnet34")
    p.add_argument("--no-pretrained", action="store_true", help="do not download ImageNet encoder weights")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    WORK = setup(args)
    BATCH, CROP_W = args.batch, args.crop_w
    TRAIN_STEPS, FT_STEPS, N_PSEUDO, ENCODER = args.train_steps, args.ft_steps, args.n_pseudo, args.encoder
    print("device:", DEV)
    IMGS = pd.read_csv(ot.artifact("manifest_images.csv"))
    VOLS = pd.read_csv(ot.artifact("manifest_volumes.csv"))
    print(len(VOLS), "volumes,", len(IMGS), "B-scans")

    # ---- Duke (or the classical fallback) ----
    DUKE = find_duke(WORK, args.duke)
    print(len(DUKE), "Duke .mat files")
    HAVE_DUKE = len(DUKE) > 0
    if HAVE_DUKE:
        allp = [p for fp in DUKE for p in duke_pairs(fp)]
        subjects = sorted({p[2] for p in allp})
        val_subj = subjects[-2:]                              # last 2 subjects held out
        train_pairs = [p for p in allp if p[2] not in val_subj]
        val_pairs = [p for p in allp if p[2] in val_subj and p[3] == "1"]
        print(f"Duke: {len(train_pairs)} train / {len(val_pairs)} val annotated B-scans; val subjects {val_subj}")
        fig, ax = plt.subplots(1, 2, figsize=(16, 4))
        ax[0].imshow(train_pairs[0][0], cmap="gray"); ax[1].imshow(np.where(train_pairs[0][1] == 255, np.nan, train_pairs[0][1]), cmap="tab10", vmin=0, vmax=9)
        ax[0].set_title("Duke B-scan"); ax[1].set_title("mask (white = unannotated)"); plt.close("all")
    else:
        print("!! Duke dataset not available -> classical pseudo-label fallback (see section 1b)")

    if not HAVE_DUKE:
        samp = IMGS.sample(min(600, len(IMGS)), random_state=0)
        allp = []
        for p in samp.path:
            im, _ = ot.to_canvas(ot.read_gray(p))
            allp.append((im, classical_labels(im), "olives", "classic"))
        train_pairs, val_pairs = allp[:-60], allp[-60:]

    # ---- supervised training ----
    model = ot.build_seg_model("Unet", ENCODER, pretrained=not args.no_pretrained).to(DEV)
    t0 = time.time()
    hist = train(model, train_pairs, TRAIN_STEPS, 3e-4)
    print(f"trained in {(time.time() - t0) / 60:.1f} min")
    dice0, mae0 = evaluate(model, val_pairs)
    print(pd.DataFrame({"dice": dice0}, index=ot.CLASS_NAMES).round(3).T)
    print("boundary MAE (px):", dict(zip(ot.BOUNDARIES, mae0.round(2))))

    # ---- self-training on OLIVES ----
    rng = np.random.default_rng(0)
    samp = IMGS.groupby("volume_id").apply(lambda g: g.sample(min(3, len(g)), random_state=0)).reset_index(drop=True)
    samp = samp.sample(min(N_PSEUDO, len(samp)), random_state=0)
    pseudo, scores = [], []
    for p in samp.path:
        im, _ = ot.to_canvas(ot.read_gray(p))
        pr = ot.predict_probs(model, im[None], DEV)[0].astype(np.float32)
        lbl, conf = pr.argmax(0).astype(np.uint8), pr.max(0)
        b, _, _ = ot.mask_to_boundaries(lbl)
        rough = np.abs(np.diff(b, 2, axis=1)).mean()
        lbl[conf < 0.9] = ot.IGNORE
        pseudo.append((im, lbl, "olives", "pseudo")); scores.append((conf.mean(), rough))
    scores = np.array(scores)
    ok = (scores[:, 0] >= np.quantile(scores[:, 0], 0.4)) & (scores[:, 1] <= np.quantile(scores[:, 1], 0.8))
    pseudo = [p for p, k in zip(pseudo, ok) if k]
    print(f"kept {len(pseudo)} / {len(scores)} pseudo-labelled OLIVES B-scans")

    if HAVE_DUKE and len(pseudo) > 50:
        state0 = {k: v.clone() for k, v in model.state_dict().items()}
        train(model, train_pairs, FT_STEPS, 1e-4, pairs_b=pseudo)
        dice1, mae1 = evaluate(model, val_pairs)
        print("Duke val dice before/after self-training:", np.nanmean(dice0[1:8]).round(4), np.nanmean(dice1[1:8]).round(4))
        if np.nanmean(dice1[1:8]) < np.nanmean(dice0[1:8]) - 0.01:
            print("self-training hurt the labelled domain -> reverting"); model.load_state_dict(state0)
        else:
            dice0, mae0 = dice1, mae1

    torch.save({"state_dict": model.state_dict(), "arch": "Unet", "encoder": ENCODER, "have_duke": HAVE_DUKE,
                "val_dice": dice0.tolist(), "val_mae": mae0.tolist()}, WORK / "seg_model.pt")
    json.dump({"val_dice": dict(zip(ot.CLASS_NAMES, map(float, dice0))), "val_boundary_mae_px": dict(zip(ot.BOUNDARIES, map(float, mae0))),
               "have_duke": HAVE_DUKE}, open(WORK / "seg_metrics.json", "w"), indent=2)

    # ---- quality control figure ----
    fig, ax = plt.subplots(2, 2, figsize=(18, 9))
    for a, (img, m, *_) in zip(ax[0], val_pairs[:2]):
        s = ot.segment_volume(model, img[None], DEV)
        overlay(a, img, s["bnd"][0], s["irf"][0], s["srf"][0], "Duke val")
    for a, p in zip(ax[1], samp.path.iloc[:2]):
        im, _ = ot.to_canvas(ot.read_gray(p)); s = ot.segment_volume(model, im[None], DEV)
        overlay(a, im, s["bnd"][0], s["irf"][0], s["srf"][0], "OLIVES " + Path(p).parent.parent.name)
    ax[0, 0].legend(fontsize=7, loc="lower left"); plt.tight_layout(); plt.savefig(WORK / "seg_qc_examples.png", dpi=110); plt.close("all")

    # ---- segment every volume (resumable) ----
    SEG_DIR = WORK / "seg"; SEG_DIR.mkdir(exist_ok=True)
    groups = {v: g.sort_values("slice").path.tolist() for v, g in IMGS.groupby("volume_id")}
    safe = lambda v: v.replace("/", "__").replace(" ", "_")

    todo = [v for v in VOLS.volume_id if v in groups and not (SEG_DIR / f"{safe(v)}.npz").exists()]
    print(len(todo), "volumes to segment")
    dl = torch.utils.data.DataLoader(VolDS(todo, groups), batch_size=None, num_workers=args.workers, prefetch_factor=2 if args.workers else None, collate_fn=keep_numpy)
    rows, t0 = [], time.time()
    for i, (v, vol, sc) in enumerate(dl):
        seg = ot.segment_volume(model, vol, DEV, batch=16)
        ot.save_seg_npz(SEG_DIR / f"{safe(v)}.npz", seg, sc)
        if i % 50 == 0:
            print(f"{i}/{len(todo)}  {(time.time() - t0) / 60:.1f} min  conf={seg['conf'].mean():.3f}")

    index = []
    for v in VOLS.volume_id:
        fp = SEG_DIR / f"{safe(v)}.npz"
        if fp.exists():
            z = np.load(fp)
            index.append(dict(volume_id=v, seg_file=fp.name, conf=float(z["conf"].mean()), W=int(z["bnd"].shape[-1]),
                              n=int(z["bnd"].shape[0]), scale=float(z["scale"])))
    index = pd.DataFrame(index); index.to_csv(WORK / "seg_index.csv", index=False)
    print(index.describe())

    # QC: lowest-confidence volumes deserve a look
    low = index.nsmallest(3, "conf")
    fig, ax = plt.subplots(1, 3, figsize=(20, 4.5))
    for a, (_, r) in zip(ax, low.iterrows()):
        d = ot.load_seg_npz(SEG_DIR / r.seg_file); mid = d["bnd"].shape[0] // 2
        im, _ = ot.to_canvas(ot.read_gray(groups[r.volume_id][mid]))
        overlay(a, im, d["bnd"][mid], title=f"{r.volume_id} conf={r.conf:.2f}")
    plt.close("all")


if __name__ == "__main__":
    main()
