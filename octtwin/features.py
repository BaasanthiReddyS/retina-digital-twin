"""Thickness maps, ETDRS-region statistics and fluid volumes (Phase 2)."""
import numpy as np

from .config import CFG, LAYERS, MAP_CHANNELS
from .image_io import um_per_px_axial


def geometry(n_slices, W):
    """Return (x_mm, y_mm) grids of shape (n_slices, W) centred on the volume centre."""
    x = (np.arange(W) - (W - 1) / 2) * CFG["LATERAL_MM"] / W
    y = (np.arange(n_slices) - (n_slices - 1) / 2) * CFG["SCAN_SPAN_MM"] / max(n_slices - 1, 1)
    return np.meshgrid(x, y)


def thickness_maps(bnd, irf_thick, srf_thick, um_px):
    """bnd (N,8,W) -> dict of (N,W) thickness maps in µm (7 layers, total, IRF, SRF)."""
    t = {name: (bnd[:, k + 1] - bnd[:, k]) * um_px for k, name in enumerate(LAYERS)}
    t["TOTAL"] = (bnd[:, 7] - bnd[:, 0]) * um_px
    t["IRF"] = irf_thick.astype(np.float32) * um_px
    t["SRF"] = srf_thick.astype(np.float32) * um_px
    return t


def etdrs_features(tmaps):
    N, W = tmaps["TOTAL"].shape
    X, Y = geometry(N, W)
    r = np.sqrt(X ** 2 + Y ** 2)
    regions = {"C": r < 0.5, "I": (r >= 0.5) & (r < 1.5), "O": (r >= 1.5) & (r < 3.0)}
    px_area = (CFG["LATERAL_MM"] / W) * (CFG["SCAN_SPAN_MM"] / max(N - 1, 1))  # mm²
    f = {}
    for name, m in tmaps.items():
        for rn, rm in regions.items():
            if rm.any():
                f[f"{name}_{rn}"] = float(np.nanmean(m[rm]))
        if name in ("IRF", "SRF", "TOTAL"):
            f[f"{name}_vol_mm3"] = float(np.nansum(m) * 1e-3 * px_area)   # µm*mm² -> mm³
            f[f"{name}_vol6mm_mm3"] = float(np.nansum(m[r < 3.0]) * 1e-3 * px_area)
    f["CST_seg"] = f["TOTAL_C"]
    f["fluid_vol_mm3"] = f["IRF_vol_mm3"] + f["SRF_vol_mm3"]
    return f


def maps_to_grid(tmaps, grid=None):
    import cv2
    gh, gw = grid or CFG["GRID"]
    return np.stack([cv2.resize(np.nan_to_num(tmaps[c]).astype(np.float32), (gw, gh),
                                interpolation=cv2.INTER_AREA) for c in MAP_CHANNELS])


def volume_features(segd):
    um = um_per_px_axial(float(segd["scale"]))
    tm = thickness_maps(segd["bnd"], segd["irf_thick"], segd["srf_thick"], um)
    return etdrs_features(tm), maps_to_grid(tm), tm
