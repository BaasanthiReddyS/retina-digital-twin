"""Image discovery, path parsing and label-table loading (Phase 0)."""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import IMG_EXT


_VISIT_RE = re.compile(r"^(w|wk|week|v|visit)[ _\-]?(\d+)$", re.I)


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def list_images(root):
    out = []
    for r, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(IMG_EXT):
                out.append(os.path.join(r, f))
    return out


def parse_image_path(p, root):
    """Heuristic parse of .../<patient>/<visit>/<eye>/<slice>.tif style paths."""
    rel = Path(p).relative_to(root)
    parts = list(rel.parts)
    low = [x.lower() for x in parts]
    d = dict(path=str(p), rel=str(rel).replace("\\", "/"))
    joined = "/".join(low)
    d["cohort"] = "DME" if "trex" in joined or "dme" in joined else ("DR" if "prime" in joined else "UNK")
    d["eye"] = next((x.upper() for x in parts[:-1] if x.upper() in ("OD", "OS")), None)
    if d["eye"] is None:
        m = re.search(r"(?<![a-z])(od|os)(?![a-z])", low[-1])
        d["eye"] = m.group(1).upper() if m else "NA"
    vi = None
    for i, x in enumerate(parts[:-1]):
        if _VISIT_RE.match(x):
            vi = i
    if vi is not None:
        m = _VISIT_RE.match(parts[vi])
        kind, num = m.group(1).lower(), int(m.group(2))
        d["visit_token"] = parts[vi]
        d["week_from_path"] = float(num) if kind.startswith("w") else np.nan
        d["visit_num"] = num
        d["patient"] = parts[vi - 1] if vi >= 1 else "P?"
    else:  # fallback: directory two levels above the file
        d["visit_token"] = parts[-3] if len(parts) >= 3 else "V?"
        d["week_from_path"] = np.nan
        nums = re.findall(r"\d+", d["visit_token"])
        d["visit_num"] = int(nums[-1]) if nums else 0
        d["patient"] = parts[-4] if len(parts) >= 4 else parts[0]
    nums = re.findall(r"\d+", Path(p).stem)
    d["slice"] = int(nums[-1]) if nums else 0
    return d


def load_label_tables(*roots):
    """Load every csv/xlsx under the given roots. Returns {relative_name: DataFrame}."""
    tables = {}
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for r, dirs, files in os.walk(root):
            for f in files:
                fp = Path(r) / f
                try:
                    if f.lower().endswith(".csv"):
                        df = pd.read_csv(fp, low_memory=False)
                    elif f.lower().endswith((".xlsx", ".xls")):
                        df = pd.read_excel(fp)
                    else:
                        continue
                except Exception as e:  # noqa
                    print("could not read", fp, e)
                    continue
                tables[str(fp)] = df
    return tables


def pick_col(df, *patterns, exclude=()):
    cols = {c: norm(c) for c in df.columns}
    for p in patterns:
        p = norm(p)
        for c, n in cols.items():
            if (n == p or p in n) and not any(norm(e) in n for e in exclude):
                return c
    return None


def find_path_col(df):
    for c in df.columns:
        s = df[c].dropna().astype(str).head(50)
        if len(s) and (s.str.contains("/") | s.str.contains(r"\\")).mean() > 0.8 and \
                s.str.lower().str.contains("|".join(e.strip(".") for e in IMG_EXT)).mean() > 0.5:
            return c
    return None


def path_key(p, depth=4):
    parts = [x for x in re.split(r"[\\/]+", str(p).strip()) if x]
    return "/".join(norm(x) for x in parts[-depth:])


BIOMARKER_PATTERNS = {
    "IRF": ["fluidirf", "irf"], "SRF": ["fluidsrf", "srf"], "DRT_ME": ["drtme", "drt"],
    "IR_HRF": ["irhrf", "hrf"], "DRIL": ["dril"], "EZ_disruption": ["disruptionofez", "ez"],
    "RPE_disruption": ["disruptionofrpe"], "PED": ["ped"], "SHRM": ["shrm"],
    "IR_hemorrhage": ["irhemorrhage"], "Atrophy": ["atrophy"], "VMT": ["vmt"],
    "PAVF": ["partiallyattached", "pavf"], "FAVF": ["fullyattached", "favf"],
    "Preretinal": ["preretinal"], "Vitreous_debris": ["vitreousdebris", "vd"],
}


def standardize_labels(df):
    """Map arbitrary OLIVES-style label columns to standard names. Returns (std_df, mapping)."""
    m = {}
    m["path"] = find_path_col(df)
    m["BCVA"] = pick_col(df, "bcva")
    m["CST"] = pick_col(df, "cst")
    m["patient_id"] = pick_col(df, "patientid", "patient", exclude=("path",))
    m["eye_id"] = pick_col(df, "eyeid", "eye", exclude=("path",))
    m["week"] = pick_col(df, "week", "visit", exclude=("path",))
    m["injection"] = pick_col(df, "injection", "inject", "treatment")
    m["slice"] = pick_col(df, "scann49", "scan", exclude=("path",))
    for k, pats in BIOMARKER_PATTERNS.items():
        used = set(v for v in m.values() if v)
        c = None
        for p in pats:
            cc = pick_col(df, p, exclude=("path", "patient", "eye"))
            if cc is not None and cc not in used:
                c = cc
                break
        m[k] = c
    out = pd.DataFrame({k: df[v] for k, v in m.items() if v is not None})
    if "path" in out:
        out["key"] = out["path"].map(path_key)
    return out, {k: v for k, v in m.items() if v is not None}
