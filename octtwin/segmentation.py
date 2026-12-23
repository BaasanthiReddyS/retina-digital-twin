"""Layer / fluid segmentation: label maps <-> boundaries, U-Net, inference, storage (Phase 1)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CLASS_NAMES, FLUID, IGNORE, N_CLASSES


def boundaries_to_mask(bnd, H, fluid=None):
    """bnd: (8, W) row positions (NaN = not annotated) -> (H, W) uint8 label map."""
    bnd = np.asarray(bnd, np.float32)
    W = bnd.shape[1]
    invalid = np.isnan(bnd).any(0)
    b = np.nan_to_num(bnd, nan=0.0)
    b = np.maximum.accumulate(b, axis=0)
    y = np.arange(H, dtype=np.float32)[:, None]
    mask = np.zeros((H, W), np.uint8)
    for k in range(b.shape[0]):
        mask += (y >= b[k][None, :]).astype(np.uint8)
    if fluid is not None:
        mask[(fluid > 0) & (mask >= 1) & (mask <= 7)] = FLUID
    mask[:, invalid] = IGNORE
    return mask


def mask_to_boundaries(lbl, smooth=5):
    """(H, W) argmax labels in 0..9 -> (8, W) float boundaries, IRF/SRF masks.

    Robust 'counting' formulation: boundary k = number of pixels whose (fluid-filled)
    layer index <= k. Always monotone, insensitive to isolated mislabeled pixels."""
    from scipy.ndimage import median_filter, label as cc_label
    H, W = lbl.shape
    L = lbl.astype(np.int16).copy()
    fl = L == FLUID
    if fl.any():
        rows = np.where(fl, 0, np.arange(H)[:, None])
        rows = np.maximum.accumulate(rows, axis=0)
        L = L[rows, np.arange(W)[None, :]]
        L[L == FLUID] = 1
    L = np.clip(L, 0, 8)
    bnd = np.stack([(L <= k).sum(0) for k in range(8)]).astype(np.float32)
    if smooth and W > smooth:
        bnd = median_filter(bnd, size=(1, smooth), mode="nearest")
    # IRF vs SRF: a fluid component is SRF if it touches the OS/RPE boundary from above
    irf = np.zeros_like(fl); srf = np.zeros_like(fl)
    if fl.any():
        comp, n = cc_label(fl)
        ys, xs = np.nonzero(fl)
        ids = comp[ys, xs]
        maxy = np.zeros(n + 1); np.maximum.at(maxy, ids, ys)
        rpe = np.zeros(n + 1); cnt = np.zeros(n + 1)
        np.add.at(rpe, ids, bnd[6, xs]); np.add.at(cnt, ids, 1)
        rpe = rpe / np.maximum(cnt, 1)
        is_srf = maxy >= rpe - 6
        srf = is_srf[comp] & fl
        irf = fl & ~srf
    return bnd, irf, srf


def build_seg_model(arch="Unet", encoder="resnet34", pretrained=True):
    import torch.nn as nn
    try:
        import segmentation_models_pytorch as smp
        Net = getattr(smp, arch)
        return Net(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
                   in_channels=1, classes=N_CLASSES)
    except Exception as e:  # fallback: plain U-Net
        print("smp unavailable -> fallback UNet:", e)
        return SimpleUNet(1, N_CLASSES)


def _block(i, o):
    import torch.nn as nn
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class SimpleUNet(nn.Module):
        def __init__(self, cin=1, ncls=N_CLASSES, w=32):
            super().__init__()
            ch = [w, w * 2, w * 4, w * 8, w * 16]
            self.enc = nn.ModuleList()
            c = cin
            for o in ch:
                self.enc.append(_block(c, o)); c = o
            self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, 2) for i in range(4)][::-1])
            self.dec = nn.ModuleList([_block(ch[i] * 2, ch[i]) for i in range(4)][::-1])
            self.head = nn.Conv2d(w, ncls, 1)

        def forward(self, x):
            skips = []
            for i, e in enumerate(self.enc):
                x = e(x)
                if i < 4:
                    skips.append(x); x = F.max_pool2d(x, 2)
            for up, dec, s in zip(self.up, self.dec, skips[::-1]):
                x = up(x)
                x = dec(torch.cat([x, s], 1))
            return self.head(x)
except ImportError:  # torch-free environments (e.g. local syntax checks)
    torch = None


def pad_to(x, mult=32):
    """Pad (..., H, W) tensor/array so H and W are multiples of mult. Returns (x, (h, w))."""
    h, w = x.shape[-2:]
    ph, pw = (-h) % mult, (-w) % mult
    if torch is not None and isinstance(x, torch.Tensor):
        x = F.pad(x, (0, pw, 0, ph), mode="reflect" if min(h, w) > max(ph, pw) else "constant")
    else:
        pads = [(0, 0)] * (x.ndim - 2) + [(0, ph), (0, pw)]
        x = np.pad(x, pads, mode="reflect")
    return x, (h, w)


def predict_probs(model, vol, device="cuda", batch=8, tta=True):
    """vol (N,H,W) float -> softmax probs (N, C, H, W) float16 (on CPU)."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(vol), batch):
            x = torch.from_numpy(vol[i:i + batch]).float()[:, None].to(device)
            x, (h, w) = pad_to(x)
            with torch.autocast(device_type="cuda" if "cuda" in str(device) else "cpu",
                                enabled="cuda" in str(device)):
                p = model(x).float().softmax(1)
                if tta:
                    p = 0.5 * (p + model(x.flip(-1)).float().softmax(1).flip(-1))
            out.append(p[..., :h, :w].half().cpu())
    return torch.cat(out).numpy()


def segment_volume(model, vol, device="cuda", batch=8, tta=True):
    """Return dict with boundaries (N,8,W), irf/srf masks (N,H,W) bool, confidence (N,)."""
    probs = predict_probs(model, vol, device, batch, tta)
    lbl = probs.argmax(1).astype(np.uint8)
    conf = probs.max(1).astype(np.float32).mean((1, 2))
    bnds, irfs, srfs = [], [], []
    for l in lbl:
        b, irf, srf = mask_to_boundaries(l)
        bnds.append(b); irfs.append(irf); srfs.append(srf)
    from scipy.ndimage import gaussian_filter1d
    bnd = np.stack(bnds)
    bnd = gaussian_filter1d(bnd, 0.7, axis=0)          # light smoothing across B-scans
    bnd = np.maximum.accumulate(bnd, axis=1)
    return dict(bnd=bnd.astype(np.float32), irf=np.stack(irfs), srf=np.stack(srfs), conf=conf, lbl=lbl)


def save_seg_npz(fp, seg, scale):
    irf = seg["irf"][:, ::2, ::2]; srf = seg["srf"][:, ::2, ::2]
    np.savez_compressed(fp, bnd=seg["bnd"].astype(np.float16),
                        irf_thick=seg["irf"].sum(1).astype(np.uint16),
                        srf_thick=seg["srf"].sum(1).astype(np.uint16),
                        irf_center=_fluid_center(seg["irf"]).astype(np.float16),
                        irf_half=np.packbits(irf, axis=-1), srf_half=np.packbits(srf, axis=-1),
                        half_shape=np.array(irf.shape), conf=seg["conf"], scale=np.float32(scale))


def _fluid_center(m):
    """Mean row of fluid per (slice, column); NaN where no fluid."""
    H = m.shape[1]
    s = m.sum(1)
    c = (m * np.arange(H)[None, :, None]).sum(1) / np.maximum(s, 1)
    return np.where(s > 0, c, np.nan)


def load_seg_npz(fp):
    z = np.load(fp)
    d = {k: z[k] for k in z.files}
    d["bnd"] = d["bnd"].astype(np.float32)
    return d
