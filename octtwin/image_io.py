"""B-scan reading, intensity normalisation and volume loading."""
import numpy as np

from .config import CFG


def read_gray(path):
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        from PIL import Image
        im = np.array(Image.open(path))
    if im.ndim == 3:
        im = im[..., :3].astype(np.float32).mean(-1)
    im = im.astype(np.float32)
    lo, hi = np.percentile(im, (0.5, 99.8))
    return np.clip((im - lo) / (hi - lo + 1e-6), 0, 1)


def to_canvas(im, H=None):
    """Resize so height == CANVAS_H, keeping aspect ratio. Returns (img, axial_scale)."""
    import cv2
    H = H or CFG["CANVAS_H"]
    h, w = im.shape
    if h == H:
        return im, 1.0
    s = H / h
    return cv2.resize(im, (max(8, int(round(w * s))), H), interpolation=cv2.INTER_AREA), s


def load_volume(slice_paths):
    """Load an ordered list of B-scan paths into (N,H,W) float32 on the canvas."""
    ims, scale = [], 1.0
    for p in slice_paths:
        im, scale = to_canvas(read_gray(p))
        ims.append(im)
    W = int(np.median([i.shape[1] for i in ims]))
    import cv2
    ims = [i if i.shape[1] == W else cv2.resize(i, (W, i.shape[0])) for i in ims]
    return np.stack(ims).astype(np.float32), scale


def um_per_px_axial(scale):
    """µm per canvas pixel given the resize factor used by to_canvas."""
    return CFG["AXIAL_UM"] / scale
