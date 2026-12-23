"""TREX-DME visit weeks and injections parsed from the trial workbook OCT-DME.xlsx."""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PATHS


# ---------------------------------------------------------------------
# TREX-DME visit schedule (real weeks + injections) from OCT-DME.xlsx
# ---------------------------------------------------------------------
# Sheets 'Monthly' / 'TREX' / 'GILA': one row per study eye (StudyID = OLIVES folder, e.g. 0201GOD),
# one 5-6 column block per visit (VisitDate, Week, ETDRS, Snellen, OCT[, Eligible for extension]).
# Dates/weeks are blanked there, but the anonymised 'TREX Vision' / 'GILA Vision' sheets keep
# (week, ETDRS) per visit -> matched back to StudyIDs through identical ETDRS sequences.
# OLIVES visit V<n> == trial visit n (verified: clinical CST identical for 930/930 labelled volumes).
def _parse_trex_sheet(xl, sheet, arm):
    df = pd.read_excel(xl, sheet, header=None)
    hdr = next(r for r in range(6) if str(df.iat[r, 0]).strip() in ("StudyID", "Study ID"))
    top = df.iloc[hdr - 1]
    h = [re.sub(r"\s+", " ", str(v)).strip().lower() for v in df.iloc[hdr]]
    starts = [(i, top[i]) for i in range(1, len(top)) if pd.notna(top[i])]
    rows = []
    for k, (c0, lab) in enumerate(starts):
        if not re.fullmatch(r"\d+", str(lab).strip()):
            continue                                         # skip endpoint / summary blocks
        c1 = starts[k + 1][0] if k + 1 < len(starts) else len(h)
        cols = {h[c]: c for c in range(c0, c1)}
        el = next((c for n, c in cols.items() if n.startswith("eligible")), None)
        for r in range(hdr + 1, len(df)):
            sid = str(df.iat[r, 0]).strip()
            if not re.fullmatch(r"\d{4}[A-Z]{3}", sid):
                continue
            g = lambda n: df.iat[r, cols[n]] if n in cols else np.nan
            rows.append(dict(sid=sid, arm=arm, visit_num=int(lab), etdrs=pd.to_numeric(g("etdrs"), errors="coerce"),
                             oct=pd.to_numeric(g("oct"), errors="coerce"),
                             eligible=pd.to_numeric(df.iat[r, el], errors="coerce") if el is not None else np.nan))
    return pd.DataFrame(rows)


def _vision_rows(xl, sheet):
    df = pd.read_excel(xl, sheet, header=None)
    out = []
    for r in range(1, len(df)):
        row = df.iloc[r].tolist()
        if not str(row[0]).strip().lower().startswith("week 0"):
            continue
        seq = [(0.0, float(row[1]))] if pd.notna(row[1]) else []
        for c in range(2, min(len(row) - 1, 50), 2):
            w, e = pd.to_numeric(row[c], errors="coerce"), pd.to_numeric(row[c + 1], errors="coerce")
            if pd.notna(e):
                seq.append((float(w) if pd.notna(w) else np.nan, float(e)))
        out.append(seq)
    return out


def build_visit_schedule(xlsx_path, monthly_interval=4.0):
    """-> DataFrame(sid, arm, visit_num, week, week_source, injection, eligible, etdrs, oct)."""
    xl = pd.ExcelFile(xlsx_path)
    L = pd.concat([_parse_trex_sheet(xl, sh, a) for sh, a in (("Monthly", "M"), ("TREX", "T"), ("GILA", "G"))
                   if sh in xl.sheet_names], ignore_index=True)
    L = L[L.etdrs.notna() | L.oct.notna()].sort_values(["sid", "visit_num"]).reset_index(drop=True)
    L["week"], L["week_source"] = np.nan, ""
    for arm, sh in (("T", "TREX Vision"), ("G", "GILA Vision")):
        if sh not in xl.sheet_names:
            continue
        vis = _vision_rows(xl, sh)
        for sid, g in L[L.arm == arm].groupby("sid"):
            gv = g[g.etdrs.notna()]
            e = gv.etdrs.values
            best = None
            for seq in vis:
                n = min(len(e), len(seq))
                if n < 4:
                    continue
                sc = np.mean(e[:n] == np.array([x[1] for x in seq[:n]]))
                if best is None or sc > best[0]:
                    best = (sc, seq)
            if best and best[0] >= 0.9:
                n = min(len(gv), len(best[1]))
                L.loc[gv.index[:n], "week"] = [x[0] for x in best[1][:n]]
                L.loc[gv.index[:n], "week_source"] = "vision_sheet"
    m = L.arm == "M"
    L.loc[m, "week"] = (L.loc[m, "visit_num"] - 1) * monthly_interval
    L.loc[m, "week_source"] = "protocol_monthly"
    # clean: weeks must increase with visit number; fill gaps by interpolation / arm-median spacing
    med_gap = {a: np.nanmedian(np.diff(g.week.values)) for a, g in L.groupby("arm")}
    for sid, g in L.groupby("sid"):
        w = g.week.values.astype(float)
        prev = -np.inf
        for i in range(len(w)):         # drop typos: must increase, and by at most 26 weeks
            if np.isfinite(w[i]) and w[i] > prev and (prev == -np.inf or w[i] - prev <= 26):
                prev = w[i]
            else:
                w[i] = np.nan
        v = g.visit_num.values.astype(float)
        if np.isfinite(w).sum() >= 2:
            fin = np.isfinite(w)
            w2 = np.interp(v, v[fin], w[fin])
            gap = med_gap.get(g.arm.iloc[0], 6.0) or 6.0
            w2[v > v[fin].max()] = w[fin][-1] + (v[v > v[fin].max()] - v[fin].max()) * gap
        else:
            w2 = (v - 1) * (med_gap.get(g.arm.iloc[0], 6.0) or 6.0)
        src = np.where(np.isfinite(w), g.week_source.values, "interpolated")
        L.loc[g.index, "week"], L.loc[g.index, "week_source"] = w2, src
    L["injection"] = 1.0    # years 1-2: monthly arm and treat-and-extend arms inject at every visit
    return L


def apply_schedule(vols, sched):
    """Attach real week / injection / arm / study-eye flags to a volume table (by folder + visit)."""
    v = vols.copy()
    v["sid"] = v.patient.astype(str)
    v["study_eye"] = v.eye == v.sid.str[-2:]
    s = sched.rename(columns={"week": "week_sched", "week_source": "week_source_sched"})
    v = v.drop(columns=[c for c in ("arm", "injection", "eligible") if c in v]).merge(
        s[["sid", "visit_num", "week_sched", "week_source_sched", "injection", "eligible", "arm"]],
        on=["sid", "visit_num"], how="left")
    has = v.week_sched.notna()
    v.loc[has, "week"], v.loc[has, "week_source"] = v.week_sched[has], v.week_source_sched[has]
    v.loc[~v.study_eye, "injection"] = np.nan          # fellow-eye treatment is unknown
    v["week"] = v.week - v.groupby("eye_uid").week.transform("min")
    return v.drop(columns=["week_sched", "week_source_sched"])


def find_schedule_xlsx():
    """Locate OCT-DME.xlsx under the labels folder (then the OLIVES folder)."""
    for root in (PATHS.labels, PATHS.olives):
        if root is None or not Path(root).exists():
            continue
        for r, _, files in os.walk(root):
            if "OCT-DME.xlsx" in files:
                return Path(r) / "OCT-DME.xlsx"
    return None
