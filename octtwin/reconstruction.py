"""Predicted surfaces, fluid and B-scans from predicted thickness changes (Phase 4)."""
import numpy as np

from .config import FLUID, MAP_CHANNELS


def upsample_map(m, shape):
    import cv2
    return cv2.resize(m.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)   # cubic overshoots -> spikes


def reconstruct_state(base, delta_maps, um_px, base_maps=None):
    """Apply predicted change in thickness maps to a full-resolution observed scan.

    base: dict(bnd (N,8,W), irf_thick (N,W), srf_thick (N,W), irf_center (N,W))
    delta_maps: (C, gh, gw) predicted minus baseline-decoded maps, µm.
    base_maps: (C, gh, gw) the scan's own grid maps (µm). When given, fluid changes are applied as a RATIO
    (a 60% drop in a region shrinks every cyst there by 60%) instead of adding a thin smooth layer, which barely
    changed thick cysts. Fluid appearing where the scan had none is added as thickness.
    Returns dict(bnd, irf_thick, srf_thick, irf_center, irf_ratio, srf_ratio, irf_new, srf_new) in canvas pixels."""
    N, _, W = base["bnd"].shape
    d = np.stack([upsample_map(delta_maps[c], (N, W)) for c in range(len(MAP_CHANNELS))]) / um_px
    bnd0 = base["bnd"]
    th0 = np.diff(bnd0, axis=1)                         # (N,7,W) layer thickness px
    dl = d[:7].transpose(1, 0, 2)
    th = np.clip(th0 + dl, 0.5, None)
    # Inside large cysts the segmentation can hand the swelling to a different layer in neighbouring A-scans, so a
    # per-layer decrease is partly lost to the clipping above (spikes; drawn retina thicker than predicted). Take the
    # lost thinning from the layers that still have thickness, so every A-scan gets the predicted TOTAL change.
    excess = np.maximum(th.sum(1) - np.maximum((th0 + dl).sum(1), 3.5), 0)
    for ks in (slice(1, 5), slice(0, 7)):              # inner layers (GCL..ONL) first, then any layer
        room = th[:, ks] - 0.5
        tot = room.sum(1)
        take = np.minimum(excess, tot)
        th[:, ks] -= room * (take / np.maximum(tot, 1e-6))[:, None, :]
        excess = excess - take
    bm = bnd0[:, 7]
    bnd = np.empty_like(bnd0)
    bnd[:, 7] = bm
    for k in range(6, -1, -1):
        bnd[:, k] = bnd[:, k + 1] - th[:, k]
    bnd = np.clip(bnd, 3, None)                        # keep the retina inside the image
    ratios, news = {}, {}
    for key, c in (("irf", 7), ("srf", 8)):
        if base_maps is not None:
            b_s = np.maximum(upsample_map(base_maps[c], (N, W)) / um_px, 0)     # local mean fluid thickness, px
            has = b_s >= 0.5
            ratios[key] = np.where(has, np.clip((b_s + d[c]) / np.maximum(b_s, 0.5), 0, 1.6), 1.0).astype(np.float32)
            news[key] = np.where(has, 0, np.clip(d[c], 0, None)).astype(np.float32)
        else:
            ratios[key] = np.ones((N, W), np.float32)
            news[key] = np.zeros((N, W), np.float32)
    if base_maps is not None:
        irf = base["irf_thick"] * ratios["irf"] + news["irf"]
        srf = base["srf_thick"] * ratios["srf"] + news["srf"]
    else:
        irf = np.clip(base["irf_thick"] + d[7], 0, None)
        srf = np.clip(base["srf_thick"] + d[8], 0, None)
    irf[irf < 3.0] = 0; srf[srf < 3.0] = 0          # <~12 µm of predicted fluid is not drawn (avoids diffuse speckle)
    news["irf"][news["irf"] < 3.0] = 0; news["srf"][news["srf"] < 3.0] = 0
    # IRF location: keep observed relative depth, default to the INL-ONL region
    total0 = np.maximum(bnd0[:, 7] - bnd0[:, 0], 1)
    frac = (base["irf_center"].astype(np.float32) - bnd0[:, 0]) / total0
    default = ((bnd[:, 3] + bnd[:, 5]) / 2 - bnd[:, 0]) / np.maximum(bnd[:, 7] - bnd[:, 0], 1)
    frac = np.where(np.isfinite(frac), frac, default)
    center = bnd[:, 0] + frac * (bnd[:, 7] - bnd[:, 0])
    # fluid cannot exceed the layer space that hosts it
    srf = np.minimum(srf, np.maximum(bnd[:, 6] - bnd[:, 4], 0))
    irf = np.minimum(irf, np.maximum(bnd[:, 6] - bnd[:, 0], 0))
    return dict(bnd=bnd, irf_thick=irf, srf_thick=srf, irf_center=center,
                irf_ratio=ratios["irf"], srf_ratio=ratios["srf"], irf_new=news["irf"], srf_new=news["srf"])


WARP_BND = [0, 5, 6, 7]      # ILM, ISM/ISE, OS/RPE, BM: surfaces that stay reliable inside large cysts


def depth_map(b_src, b_dst, H):
    """(N,8,W) source / destination boundaries -> (N,H,W) source row for every destination row
    (piecewise-linear between corresponding boundaries; image top and bottom fixed)."""
    N, K, W = b_src.shape
    ks = np.concatenate([np.zeros((N, 1, W)), np.maximum.accumulate(b_src, 1), np.full((N, 1, W), H - 1.0)], 1)
    kd = np.concatenate([np.zeros((N, 1, W)), np.maximum.accumulate(b_dst, 1), np.full((N, 1, W), H - 1.0)], 1)
    kd = kd + np.arange(K + 2)[None, :, None] * 1e-3
    y = np.arange(H, dtype=np.float32)[None, :, None]
    out = np.zeros((N, H, W), np.float32)
    for k in range(K + 1):
        a, b = kd[:, k][:, None], kd[:, k + 1][:, None]
        t = (y - a) / np.maximum(b - a, 1e-3)
        seg = (y >= a) & ((y < b) | (k == K))
        out = np.where(seg, ks[:, k][:, None] + t * (ks[:, k + 1] - ks[:, k])[:, None], out)
    return np.clip(out, 0, H - 1)


def _scale_mask(mask, ratio):
    """Shrink (ratio<1) or grow (ratio>1) the fluid of every A-scan around its own centre, keeping cyst shapes:
    mask (N,H,W) bool, ratio (N,W)."""
    if not mask.any():
        return mask
    y = np.arange(mask.shape[1], dtype=np.float32)[None, :, None]
    cnt = mask.sum(1)
    c = (mask * y).sum(1) / np.maximum(cnt, 1)
    dist = np.abs(y - c[:, None, :])
    ext = np.where(mask, dist, 0).max(1) + 0.5
    r = ratio[:, None, :]
    shrink = mask & (dist <= r * ext[:, None, :])
    grow = (dist <= r * ext[:, None, :]) & (cnt[:, None, :] > 0)
    return np.where(r <= 1, shrink, grow)


def predicted_fluid(st, base_bnd, irf0, srf0, H):
    """Predicted fluid masks (irf, srf) (N,H,W): the scan's REAL cysts, shrunk/grown by the predicted local ratio,
    carried to the predicted layer geometry; plus new fluid bands where the scan had none."""
    R = WARP_BND                                        # same correspondence as the B-scan warp
    sy = np.rint(depth_map(base_bnd[:, R], st["bnd"][:, R], H)).astype(np.int64)
    # carrying a cyst to the thinner geometry already shrinks it: only the remaining part of the ratio is applied here
    squeeze = np.clip((st["bnd"][:, 5] - st["bnd"][:, 0]) / np.maximum(base_bnd[:, 5] - base_bnd[:, 0], 1), 0.05, None)
    out = []
    for m, rk, nk in ((irf0, "irf_ratio", "irf_new"), (srf0, "srf_ratio", "srf_new")):
        r = st[rk]
        if rk == "irf_ratio":
            r = np.where(r <= 0, 0, np.clip(r / squeeze, 0, np.maximum(r, 1)))
        m2 = _scale_mask(m, r)
        m2 = np.take_along_axis(m2, sy, 1)
        out.append(m2)
    y = np.arange(H, dtype=np.float32)[None, :, None]
    out[0] |= (np.abs(y - st["irf_center"][:, None, :]) <= st["irf_new"][:, None, :] / 2) & (st["irf_new"][:, None, :] > 0)
    out[1] |= (y <= st["bnd"][:, 6][:, None, :]) & (y > (st["bnd"][:, 6] - st["srf_new"])[:, None, :])
    return out[0], out[1]


def state_to_labels(st, H, fluid=None):
    """Rasterise a twin state into (N,H,W) labels (0..9) — the predicted 3D segmentation.
    fluid: optional (irf_mask, srf_mask) from predicted_fluid; otherwise fluid is drawn as one band per A-scan."""
    N, _, W = st["bnd"].shape
    y = np.arange(H, dtype=np.float32)[None, :, None]
    lab = np.zeros((N, H, W), np.uint8)
    for k in range(8):
        lab += (y >= st["bnd"][:, k][:, None, :]).astype(np.uint8)
    if fluid is not None:
        irf, srf = fluid
    else:
        irf = (np.abs(y - st["irf_center"][:, None, :]) <= st["irf_thick"][:, None, :] / 2) & \
              (st["irf_thick"][:, None, :] > 0)
        srf = (y <= st["bnd"][:, 6][:, None, :]) & (y > (st["bnd"][:, 6] - st["srf_thick"])[:, None, :])
    # anatomical confinement: intraretinal fluid above the ISM boundary; subretinal fluid between the photoreceptors
    # (ISM/ISE) and the RPE. Real cysts carried from the scan may reach up to the NFL: inside large cysts the
    # inner-layer boundaries are unreliable, and cutting at GCL/IPL there erased whole A-scans of fluid.
    irf = irf & (y >= st["bnd"][:, 1 if fluid is not None else 2][:, None, :]) & (y <= st["bnd"][:, 5][:, None, :])
    srf = srf & (y >= st["bnd"][:, 5][:, None, :])
    inside = (lab >= 1) & (lab <= 7)
    lab[(irf | srf) & inside] = FLUID
    return lab


def _inpaint_layers(img, b, mask, rng, per=12):
    """Fill masked (fluid) pixels of a B-scan with retinal texture: every layer is resampled to `per` rows per
    A-scan (layer-flattened image), masked samples are interpolated along each flattened row from the nearest
    fluid-free A-scans, mapped back, and given speckle with the scan's own tissue noise level."""
    from scipy.ndimage import gaussian_filter
    H, W = img.shape
    kb = np.clip(np.maximum.accumulate(np.asarray(b, np.float32), 0), 0, H - 1)        # (K, W) monotone boundaries
    K = kb.shape[0]
    fr = (np.arange(per) + 0.5) / per
    Y = kb[:-1, None, :] + fr[None, :, None] * (kb[1:] - kb[:-1])[:, None, :]           # (K-1, per, W)
    yi = np.clip(np.rint(Y).astype(int), 0, H - 1).reshape(-1, W)
    xs = np.arange(W)
    F, Fm = img[yi, xs].copy(), mask[yi, xs]
    for r in range(F.shape[0]):
        ok = ~Fm[r]
        if (~ok).any() and ok.sum() >= 2:
            F[r, ~ok] = np.interp(xs[~ok], xs[ok], F[r, ok])
    out = img.copy()
    yy, xx = np.nonzero(mask)
    k = (kb[:, xx] <= yy[None, :]).sum(0) - 1
    inside = (k >= 0) & (k <= K - 2)
    kc = np.clip(k, 0, K - 2)
    t = (yy - kb[kc, xx]) / np.maximum(kb[kc + 1, xx] - kb[kc, xx], 1e-3)
    row = kc * per + np.clip((t * per).astype(int), 0, per - 1)
    tissue = np.where(mask, np.nan, img)
    smooth = gaussian_filter(np.nan_to_num(tissue, nan=float(np.nanmedian(tissue))), 6)
    noise_sd = float(np.nanstd((img - gaussian_filter(img, 1.5))[~mask & (img > 0.05)])) if (~mask).any() else 0.04
    out[yy, xx] = np.where(inside, F[row, xx], smooth[yy, xx])
    # where a whole A-scan is cyst the segmentation puts it inside one layer, so neighbouring A-scans can take
    # different layers' texture -> vertical stripes. Smooth the filled area ALONG the retina (x) only, and keep it
    # within the brightness range of the surrounding tissue
    wide = gaussian_filter(out, (1.0, 10.0))
    lo, hi = np.nanpercentile(tissue, 5), np.nanpercentile(tissue, 95)
    out[yy, xx] = np.clip(wide[yy, xx], lo, hi) + rng.normal(0, noise_sd, len(yy))
    return out


def warp_bscan(img, b_src, b_dst, fluid_src, fluid_dst, rng=None):
    """Synthesise a predicted B-scan: piecewise-linear depth warp between corresponding
    boundaries, then remove resolved fluid and paint new fluid."""
    from scipy.ndimage import gaussian_filter
    rng = rng or np.random.default_rng(0)
    H, W = img.shape
    # texture follows the surfaces that stay reliable inside cysts (ILM, ISM/ISE, OS/RPE, BM); the inner boundaries jump
    # between A-scans there and would tear the image into vertical stripes
    b_src, b_dst = np.asarray(b_src)[WARP_BND], np.asarray(b_dst)[WARP_BND]
    src = img.copy()
    if fluid_src is not None and fluid_src.any():     # inpaint observed fluid with the texture of the SAME layer
        src = _inpaint_layers(src, b_src, fluid_src, rng)
    out, keep = np.empty_like(src), np.empty_like(src)       # resolved-fluid image; scan with its cysts
    ys = np.arange(H, dtype=np.float32)
    raw = np.where(fluid_src, img, np.nan) if fluid_src is not None else np.full_like(img, np.nan)
    for x in range(W):
        ks = np.concatenate([[0], np.maximum.accumulate(b_src[:, x]), [H - 1]])
        kd = np.concatenate([[0], np.maximum.accumulate(b_dst[:, x]), [H - 1]])
        kd = kd + np.arange(len(kd)) * 1e-3
        src_y = np.interp(ys, kd, ks)
        out[:, x] = np.interp(src_y, ys, src[:, x])
        keep[:, x] = raw[np.clip(np.rint(src_y).astype(int), 0, H - 1), x]
    if fluid_dst is not None and fluid_dst.any():
        # predicted cysts are shrunk per A-scan -> merge neighbouring columns (wider blur along x) and round the edges
        soft = gaussian_filter(fluid_dst.astype(np.float32), (2.0, 5.0))
        soft = gaussian_filter(np.clip((soft - 0.3) / 0.4, 0, 1), 0.8)
        # predicted fluid takes the intensity/speckle of this scan's own fluid (hyporeflective, not pure black)
        fv = float(np.percentile(img[fluid_src], 25)) if fluid_src is not None and fluid_src.sum() > 50 else 0.08
        dark = np.clip(fv + rng.normal(0, 0.03, out.shape), 0, 1)
        dark = np.where(np.isfinite(keep), keep, dark)         # persisting cysts keep their real appearance
        out = out * (1 - soft) + dark * soft
    return np.clip(out, 0, 1)
