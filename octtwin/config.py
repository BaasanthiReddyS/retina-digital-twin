"""Constants and paths shared by every phase."""
import os
import random
from pathlib import Path

import numpy as np


class _Paths:
    """Data locations. Set them with --olives/--labels/--work or OCTTWIN_OLIVES/_LABELS/_WORK."""
    olives = Path(os.environ.get("OCTTWIN_OLIVES", "data/OLIVES"))
    labels = Path(os.environ.get("OCTTWIN_LABELS", "data/labels"))
    work = Path(os.environ.get("OCTTWIN_WORK", "outputs"))


PATHS = _Paths()


def artifact(name):
    """Path of a file produced by an earlier phase, inside the work directory."""
    p = PATHS.work / name
    if not p.exists():
        raise FileNotFoundError(f"{p} not found - run the phase that creates it first (see README.md)")
    return p


CFG = dict(
    DISEASE="DME",            # "DME" (TREX-DME, recommended) | "DR" (PRIME) | "BOTH"
    CANVAS_H=496,             # network input height (Spectralis B-scans are 496 px tall)
    AXIAL_UM=3.87,            # Spectralis axial resolution, µm / pixel (native height)
    LATERAL_MM=6.0,           # physical width of one B-scan (mm)   -> checked against CST in phase 2
    SCAN_SPAN_MM=5.8,         # distance first -> last B-scan (mm)
    N_BSCANS=49,
    MIN_SLICES=40,            # drop volumes with fewer B-scans
    GRID=(25, 32),            # resolution of thickness maps used by the dynamics model
    DEFAULT_VISIT_INTERVAL_WK=6.0,   # only used when weeks cannot be derived (TREX V1..Vn)
    INJECT_AT_EVERY_VISIT=True,       # PRIME & TREX protocols inject at (almost) every visit
    SEED=42,
)

BOUNDARIES = ["ILM", "NFL/GCL", "IPL/INL", "INL/OPL", "OPL/ONL", "ISM/ISE", "OS/RPE", "BM"]
LAYERS = ["NFL", "GCL+IPL", "INL", "OPL", "ONL+IS", "ISE+OS", "RPE"]   # layer k lies between boundary k-1 and k
CLASS_NAMES = ["vitreous"] + LAYERS + ["choroid", "fluid"]             # 10 classes
N_CLASSES = len(CLASS_NAMES)
FLUID = 9
IGNORE = 255
MAP_CHANNELS = LAYERS + ["IRF", "SRF"]                                 # 9 thickness-map channels

IMG_EXT = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")


def seed_everything(seed=CFG["SEED"]):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
