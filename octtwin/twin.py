"""DigitalTwin: scan -> segmentation -> simulation -> 3D / images / metrics (Phase 4)."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import BOUNDARIES, CFG, FLUID, LAYERS
from .features import etdrs_features, maps_to_grid, thickness_maps
from .image_io import load_volume, um_per_px_axial
from .progression import load_twin, make_schedules, personalize_eye, simulate, static_covariates
from .reconstruction import predicted_fluid, reconstruct_state, state_to_labels, warp_bscan
from .rendering import (SLAB_COLORS, _valid_columns, fluid_mesh, plotly_traces, slab_traces, surface_to_mesh,
                        surface_xyz, write_obj)
from .segmentation import _fluid_center, build_seg_model, segment_volume


def _centre_mask(shape):
    gh, gw = shape
    yy, xx = np.meshgrid((np.arange(gh) - (gh - 1) / 2) * CFG["SCAN_SPAN_MM"] / gh,
                         (np.arange(gw) - (gw - 1) / 2) * CFG["LATERAL_MM"] / gw, indexing="ij")
    return np.sqrt(yy ** 2 + xx ** 2) < 0.5


def grid_metrics(m):
    """m (..., C, gh, gw) thickness maps -> dict of arrays: CST, fluid volume (mm³), centre thickness per layer."""
    cm = _centre_mask(m.shape[-2:])
    area = CFG["LATERAL_MM"] * CFG["SCAN_SPAN_MM"]
    out = {"CST": m[..., :7, :, :].sum(-3)[..., cm].mean(-1),
           "IRF_mm3": m[..., 7, :, :].mean((-1, -2)) * 1e-3 * area,
           "SRF_mm3": m[..., 8, :, :].mean((-1, -2)) * 1e-3 * area}
    for c, n in enumerate(LAYERS):
        out[n + "_C"] = m[..., c, :, :][..., cm].mean(-1)
    return out


class DigitalTwin:
    """Usage:
        tw = DigitalTwin(seg_ckpt, twin_ckpt).load_scan(list_of_bscan_paths, bcva0=70).run(SCHEDULES, 52)
        tw.metrics(); tw.figure_3d(); tw.predicted_bscan("untreated", 52); tw.export_obj(dir)"""

    def __init__(self, seg_ckpt, twin_ckpt, device=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(seg_ckpt, map_location=self.dev, weights_only=False)
        if any(k.startswith(("encoder.", "decoder.")) for k in ck["state_dict"]):
            try:
                import segmentation_models_pytorch  # noqa: F401
            except ImportError:
                raise ImportError("seg_model.pt was trained with segmentation_models_pytorch — run "
                                  "`!pip -q install segmentation-models-pytorch` (Internet ON) and restart the cell") from None
        self.seg = build_seg_model(ck.get("arch", "Unet"), ck.get("encoder", "resnet34"), pretrained=False).to(self.dev)
        self.seg.load_state_dict(ck["state_dict"]); self.seg.eval()
        self.codec, self.models, self.tck = load_twin(twin_ckpt, self.dev)

    # ---- 1. observe -------------------------------------------------------
    def load_scan(self, slice_paths, bcva0=np.nan, disease=None, prior_inj=(), arm=None, maps_ss=None):
        """Observe a scan. For STATE ASSIMILATION (personalisation) pass the eye's most recent follow-up scan here,
        with maps_ss = thickness maps of its untreated baseline scan and prior_inj = earlier injection weeks
        (negative, relative to this scan): forecasts then start from what was last seen."""
        vol, sc = load_volume(slice_paths)
        seg = segment_volume(self.seg, vol, self.dev, batch=16)
        self.vol, self.scale, self.um = vol, sc, um_per_px_axial(sc)
        self.base = dict(bnd=seg["bnd"], irf_thick=seg["irf"].sum(1).astype(np.float32),
                         srf_thick=seg["srf"].sum(1).astype(np.float32), irf_center=_fluid_center(seg["irf"]))
        self.fluid0 = seg["irf"] | seg["srf"]
        self.irf0, self.srf0 = seg["irf"].astype(bool), seg["srf"].astype(bool)
        self.lab0 = seg["lbl"]
        tm = thickness_maps(self.base["bnd"], self.base["irf_thick"], self.base["srf_thick"], self.um)
        self.maps0, self.feat0 = maps_to_grid(tm), etdrs_features(tm)
        self.s = static_covariates(disease or CFG["DISEASE"], bcva0, arm)
        self.prior_inj = list(prior_inj)
        self.dec0 = self.codec.decode(self.codec.encode(self.maps0[None]))[0]
        self.maps_ss = None if maps_ss is None else np.asarray(maps_ss, np.float32)
        self.pers = None
        return self

    # ---- 1b. personalise (data assimilation) --------------------------------
    def personalize(self, obs_weeks, obs_maps, schedule, **kw):
        """Fit this eye's drug-response size and speed to follow-up observations.
        obs_weeks: weeks after the baseline scan; obs_maps: (n, C, gh, gw) thickness maps of those visits
        (from Phase-2 feature_maps or from maps_from_scan); schedule: injection weeks used up to then."""
        self.pers = personalize_eye(self.models, self.codec, self.maps0, self.s, obs_weeks, obs_maps, schedule,
                                    self.prior_inj, self.dev, **kw)
        return self.pers

    def maps_from_scan(self, slice_paths):
        """Segment another visit of the same eye and return its thickness maps (for personalize)."""
        vol, sc = load_volume(slice_paths)
        seg = segment_volume(self.seg, vol, self.dev, batch=16)
        tm = thickness_maps(seg["bnd"], seg["irf"].sum(1), seg["srf"].sum(1), um_per_px_axial(sc))
        return maps_to_grid(tm)

    # ---- 2. simulate ------------------------------------------------------
    def run(self, scenarios=None, weeks=52):
        self.weeks, self.sim = int(weeks), {}
        for name, sch in (scenarios or make_schedules(self.weeks)).items():
            if isinstance(sch, str) and sch.upper() == "PRN":
                sch = self.prn_schedule(self.weeks)
            maps, bc = simulate(self.models, self.codec, self.maps0, self.s, self.weeks, sch, self.prior_inj, self.dev,
                                maps_ss=getattr(self, "maps_ss", None), pers=self.pers)
            self.sim[name] = dict(maps=maps, bcva=bc, schedule=list(sch))
        self._cache = {}
        return self

    def prn_schedule(self, weeks, loading=(0, 4, 8), every=4, rise=0.10):
        """Pro-re-nata schedule for THIS eye, decided by the twin itself: loading doses, then at every visit
        (every `every` weeks) inject if the predicted CST is >= (1 + rise) x its lowest value so far
        (DRCR-style 'worsened by 10 % from best' re-treatment rule)."""
        sch = [float(w) for w in loading if w <= weeks]
        for v in range(int(max(loading)) + every, int(weeks) + 1, every):
            maps, _ = simulate(self.models, self.codec, self.maps0, self.s, v, sch, self.prior_inj, self.dev,
                               maps_ss=getattr(self, "maps_ss", None), pers=self.pers)
            c = grid_metrics(maps)["CST"].mean(0)
            if c[v] >= (1 + rise) * c.min():
                sch.append(float(v))
        return sch

    def apply_blend(self, tau=64.0, w_inf=0.75, names=None):
        """Data-assimilation blend (validated in 03b): when this twin was started from a FOLLOW-UP scan, shrink every
        predicted change towards that scan: maps(t) = maps(0) + w(t) * (maps(t) - maps(0)),
        w(t) = w_inf * (1 - exp(-t / tau)). Short horizons trust the scan, long horizons the model."""
        w = w_inf * (1.0 - np.exp(-np.arange(self.weeks + 1) / float(tau)))
        for n in (names or list(self.sim)):
            mp, bc = self.sim[n]["maps"], self.sim[n]["bcva"]
            self.sim[n]["maps"] = mp[:, :1] + w[None, :, None, None, None] * (mp - mp[:, :1])
            self.sim[n]["bcva"] = bc[:, :1] + w[None, :] * (bc - bc[:, :1])
        self._cache = {}
        return self

    def metrics(self):
        """Per scenario / week: mean and ensemble range of CST, fluid, layer thickness, BCVA (delta-corrected)."""
        g0, gd = grid_metrics(self.maps0), grid_metrics(self.dec0)
        rows = []
        for name, r in self.sim.items():
            gm = grid_metrics(r["maps"])                     # each (E, T)
            for w in range(self.weeks + 1):
                row = dict(scenario=name, week=w, injected=w in r["schedule"])
                for k in gm:
                    v = g0[k] + gm[k][:, w] - gd[k]
                    row[k], row[k + "_lo"], row[k + "_hi"] = float(v.mean()), float(v.min()), float(v.max())
                b = r["bcva"][:, w]
                row["BCVA"], row["BCVA_lo"], row["BCVA_hi"] = float(b.mean()), float(b.min()), float(b.max())
                rows.append(row)
        df = pd.DataFrame(rows)
        # the same numbers anchored to this scan's own measurements (CST_seg, fluid volume), relative to each
        # scenario's week 0 -> every panel starts exactly where the ground truth starts
        c0 = float(self.feat0.get("CST_seg", np.nan)); f0 = float(self.feat0.get("fluid_vol_mm3", np.nan))
        fl = df.IRF_mm3 + df.SRF_mm3
        w0 = df.groupby("scenario").week.transform("min") == df.week
        cst_0 = df.CST.where(w0).groupby(df.scenario).transform("max")
        fl_0 = fl.where(w0).groupby(df.scenario).transform("max")
        df["CST_scan"] = c0 + df.CST - cst_0
        df["fluid_scan"] = np.where(fl_0 > 1e-3, f0 * fl / fl_0.clip(lower=1e-3), f0 + fl - fl_0).clip(min=0)
        return df

    # ---- 3. reconstruct ---------------------------------------------------
    def state(self, name, week, cache=True):
        key = (name, int(week))
        if key in self._cache:
            return self._cache[key]
        mp = self.sim[name]["maps"]
        delta = mp[:, int(week)].mean(0) - mp[:, 0].mean(0)       # change since this forecast's week 0 -> week 0 == the scan
        st = reconstruct_state(self.base, delta, self.um, base_maps=self.maps0)
        H = self.vol.shape[1]
        out = (st, state_to_labels(st, H, fluid=predicted_fluid(st, self.base["bnd"], self.irf0, self.srf0, H)))
        if cache:
            self._cache[key] = out
        return out

    def predicted_bscan(self, name, week, i=None, state=None):
        i = self.vol.shape[0] // 2 if i is None else i
        st, lab = state or self.state(name, week)
        return warp_bscan(self.vol[i], self.base["bnd"][i], st["bnd"][i], self.fluid0[i], lab[i] == FLUID)

    def predicted_volume(self, name, week, state=None, cache=False):
        """Predicted OCT volume (N, H, W) of a scenario at a week (49 warped B-scans, ~50 MB: not cached by default)."""
        key = ("vol", name, int(week))
        if key in self._cache:
            return self._cache[key]
        stt = state or self.state(name, week)
        v = np.stack([self.predicted_bscan(name, week, i, stt) for i in range(self.vol.shape[0])])
        if cache:
            self._cache[key] = v
        return v

    # ---- 3b. ground truth: the patient's real follow-up scans ----------------
    OBSERVED = "observed"

    def add_observations(self, visits):
        """visits: [(week, slice_paths), ...] of the SAME eye, weeks on this twin's clock (0 = the loaded scan).
        Each real volume is segmented; the scenario name 'observed' then shows the real course (blended between
        visits) in figure_slabs / render_progression next to the predicted scenarios."""
        from scipy.ndimage import zoom
        N = self.vol.shape[0]
        self.obs = []
        for wk, paths in sorted(visits, key=lambda x: x[0]):
            vol, sc = load_volume(paths)
            seg = segment_volume(self.seg, vol, self.dev, batch=16)
            if vol.shape[0] != N:                                   # e.g. a 48-slice volume -> resample to N
                f = N / vol.shape[0]
                vol = zoom(vol, (f, 1, 1), order=1)
                seg = dict(bnd=zoom(seg["bnd"], (f, 1, 1), order=1), irf=zoom(seg["irf"], (f, 1, 1), order=0),
                           srf=zoom(seg["srf"], (f, 1, 1), order=0), lbl=zoom(seg["lbl"], (f, 1, 1), order=0))
            # align depth to the loaded scan on Bruch's membrane (patients sit differently at every visit)
            dy = int(round(np.median(self.base["bnd"][:, 7]) - np.median(seg["bnd"][:, 7])))
            if dy:
                H = vol.shape[1]
                def shift(a, fill):
                    out = np.full_like(a, fill)
                    if dy > 0: out[:, dy:] = a[:, :H - dy]
                    else: out[:, :H + dy] = a[:, -dy:]
                    return out
                vol, lbl = shift(vol, 0), shift(seg["lbl"], 0)
                irf, srf = shift(seg["irf"], False), shift(seg["srf"], False)
                seg = dict(bnd=np.clip(seg["bnd"] + dy, 0, H - 1), irf=irf, srf=srf, lbl=lbl)
            st = dict(bnd=seg["bnd"], irf_thick=seg["irf"].sum(1).astype(np.float32),
                      srf_thick=seg["srf"].sum(1).astype(np.float32), irf_center=_fluid_center(seg["irf"]))
            tm = thickness_maps(st["bnd"], st["irf_thick"], st["srf_thick"], um_per_px_axial(sc))
            f_ = etdrs_features(tm)
            self.obs.append(dict(week=float(wk), st=st, lab=seg["lbl"].astype(np.uint8), vol=vol,
                                 CST=f_["CST_seg"], fluid=f_["fluid_vol_mm3"]))
        return self

    def observed_at(self, week, blend=True):
        """Real state at `week`: the visits either side are blended linearly (geometry + OCT texture + metrics);
        fluid comes from the nearer real visit. Returns (st, lab, vol, info)."""
        o = self.obs; ws = np.array([x["week"] for x in o])
        if week <= ws[0]:
            a = b = o[0]; t = 0.0
        elif week >= ws[-1]:
            a = b = o[-1]; t = 0.0
        else:
            i = int(np.searchsorted(ws, week, side="right")); a, b = o[i - 1], o[i]
            t = (week - a["week"]) / max(b["week"] - a["week"], 1e-6) if blend else 0.0
        mix = lambda x, y: (1 - t) * x + t * y
        st = dict(bnd=mix(a["st"]["bnd"], b["st"]["bnd"]))
        near = a if t < 0.5 else b
        st.update({k: near["st"][k] for k in ("irf_thick", "srf_thick", "irf_center")})
        info = dict(CST=mix(a["CST"], b["CST"]), fluid=mix(a["fluid"], b["fluid"]),
                    visit=near["week"], exact=(t == 0.0 or abs(week - near["week"]) < 0.5))
        return st, near["lab"], mix(a["vol"], b["vol"]), info

    PANEL_TITLES = {"observed": "GROUND TRUTH: patient's real scans", "actual_schedule": "PREDICTED: actual injections",
                    "untreated": "PREDICTED: untreated", "stop_now": "PREDICTED: stop injections now"}

    def _panel_title(self, s):
        return self.PANEL_TITLES.get(s, s.replace("_", " "))
    def _frame_state(self, name, w):
        """(st, lab, vol, info) for a predicted scenario or the observed ground truth at week w."""
        if name == self.OBSERVED:
            return self.observed_at(w)
        stt = self.state(name, w, cache=False)
        vol = self.vol if w == 0 else self.predicted_volume(name, w, state=stt)
        return stt[0], stt[1], vol, None
    # ---- 4. render --------------------------------------------------------
    def figure_3d(self, scenarios=None, weeks=None, step=4):
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        scenarios = list(scenarios or list(self.sim)[:2])
        weeks = list(weeks or range(0, self.weeks + 1, 4))
        fig = make_subplots(1, len(scenarios), specs=[[{"type": "scene"}] * len(scenarios)],
                            subplot_titles=[s.replace("_", " ") for s in scenarios])

        def traces(w):
            out = []
            for sname in scenarios:
                st, lab = self.state(sname, w)
                out += plotly_traces(st, lab, self.um, step)
            return out

        first = traces(weeks[0]); n_per = len(first) // len(scenarios)
        for j, t in enumerate(first):
            fig.add_trace(t, 1, j // n_per + 1)
        fig.frames = [go.Frame(data=traces(w), name=str(w), traces=list(range(len(first)))) for w in weeks]
        zr = [-(self.base["bnd"][:, 7].max() + 20) * self.um / 250, 0]
        scene = dict(xaxis_title="nasal–temporal (mm)", yaxis_title="inferior–superior (mm)", zaxis_title="depth (×4)",
                     zaxis=dict(range=zr), aspectmode="manual", aspectratio=dict(x=1, y=1, z=0.45))
        fig.update_layout(**{("scene" if j == 0 else f"scene{j + 1}"): scene for j in range(len(scenarios))})
        fig.update_layout(height=650, title="OCT digital twin — predicted 3D retina (surfaces) and fluid (cyan)",
                          updatemenus=[dict(type="buttons", x=0.05, y=0.05, buttons=[
                              dict(label="▶ play", method="animate", args=[None, {"frame": {"duration": 400, "redraw": True}, "fromcurrent": True}]),
                              dict(label="❚❚", method="animate", args=[[None], {"mode": "immediate", "frame": {"duration": 0}}])])],
                          sliders=[dict(currentvalue={"prefix": "week "}, steps=[
                              dict(label=str(w), method="animate", args=[[str(w)], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}])
                              for w in weeks])])
        return fig

    def figure_slabs(self, scenarios=None, weeks=None, style="tinted", exag=2.5, step=6, nsub=4,
                     cut=(0.0, 0.0, 0.45), title=None, fluid_ds=3):
        """Animated 3D block of solid, OCT-textured retinal layer slabs with a terraced cut-away corner,
        one panel per scenario, slider over weeks. Uses the predicted OCT volume of each week as texture."""
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        scenarios = list(scenarios or list(self.sim)[:2])
        weeks = list(weeks or [0, self.weeks])

        ztop = [-np.inf]
        crange = _valid_columns(self.vol)                     # one column range -> same mesh in every panel/frame

        def traces(w):
            out = []
            for sname in scenarios:
                st, lab, vol, _ = self._frame_state(sname, w)
                out += slab_traces(st, lab, vol, self.um, exag=exag, style=style, step=step, nsub=nsub, cut=cut,
                                   fluid_ds=fluid_ds, col_range=crange)
            for t in out:
                if t.z is not None and len(t.z) > 1:
                    ztop[0] = max(ztop[0], float(np.max(t.z)))
            return out

        first = traces(weeks[0]); n_per = len(first) // len(scenarios)
        fig = make_subplots(1, len(scenarios), specs=[[{"type": "scene"}] * len(scenarios)],
                            subplot_titles=[self._panel_title(s) for s in scenarios], horizontal_spacing=0.01)
        for j, t in enumerate(first):
            t.legendgroup = t.name
            t.showlegend = j < n_per
            fig.add_trace(t, 1, j // n_per + 1)
        frames = []
        for w in weeks:
            data = []
            for t in traces(w):
                if t.intensity is not None:      # slab: same vertices/topology every week -> only depth + texture change
                    d = dict(type="mesh3d", z=t.z, intensity=t.intensity)
                else:                            # fluid: surface changes shape -> send everything
                    d = dict(type="mesh3d", x=t.x, y=t.y, z=t.z, i=t.i, j=t.j, k=t.k, opacity=t.opacity)
                data.append(d)
            frames.append(go.Frame(data=data, name=str(w), traces=list(range(len(first)))))
        fig.frames = frames
        zmin = -(self.base["bnd"][:, 7].max() + 250 / self.um) * self.um / 1000 * exag
        zmax = ztop[0] + 0.05 * (ztop[0] - zmin)                 # fits every frame (retina may thicken)
        scene = dict(xaxis=dict(title="nasal-temporal (mm)", backgroundcolor="rgb(18,18,24)"),
                     yaxis=dict(title="inferior-superior (mm)", backgroundcolor="rgb(18,18,24)"),
                     zaxis=dict(title=f"depth (x{exag:g})", range=[zmin, zmax], backgroundcolor="rgb(18,18,24)",
                                showticklabels=False),
                     aspectmode="manual", aspectratio=dict(x=1, y=0.97, z=max(zmax - zmin, 0.6) / 6),   # true proportions
                     camera=dict(eye=dict(x=1.05, y=-1.15, z=0.72)))
        fig.update_layout(**{("scene" if j == 0 else f"scene{j + 1}"): scene for j in range(len(scenarios))})
        fig.update_layout(height=700, paper_bgcolor="rgb(12,12,16)", font=dict(color="#e8e8e8"),
                          title=title or "OCT digital twin - retinal layer slabs (OCT-textured), fluid in cyan",
                          legend=dict(itemclick="toggle", bgcolor="rgba(0,0,0,0.3)"),
                          updatemenus=[dict(type="buttons", x=0.02, y=0.02, buttons=[
                              dict(label="play", method="animate", args=[None, {"frame": {"duration": 700, "redraw": True}, "fromcurrent": True}]),
                              dict(label="pause", method="animate", args=[[None], {"mode": "immediate", "frame": {"duration": 0}}])])],
                          sliders=[dict(currentvalue={"prefix": "week "}, steps=[
                              dict(label=str(w), method="animate", args=[[str(w)], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}])
                              for w in weeks])])
        return fig

    def render_progression(self, out_path, scenarios=None, weeks=None, style="tinted", exag=2.5, step=6, nsub=3,
                           cut=(0.0, 0.0, 0.45), fps=8, width=1600, height=980, engine="auto", week_offset=0.0,
                           title="OCT digital twin", fluid_xray=True):
        """Week-by-week 3D progression video of the slab block (scenarios side by side, fixed camera, week counter
        and CST / fluid per panel). Writes MP4 (needs imageio-ffmpeg) or falls back to GIF. Returns the file path.
        engine: 'plotly' (kaleido + Chrome), 'mpl' (matplotlib, slower, no browser needed) or 'auto'."""
        import imageio
        scenarios = list(scenarios or list(self.sim)[:2])
        weeks = [int(w) for w in (weeks if weeks is not None else range(0, self.weeks + 1))]
        M = self.metrics().set_index(["scenario", "week"])
        out_path = Path(out_path); tmp = out_path.parent / (out_path.stem + "_frames"); tmp.mkdir(parents=True, exist_ok=True)
        # 1) geometry + texture for every week (no caching of the 50 MB volumes)
        series, ztop = {}, -np.inf
        crange, infos = _valid_columns(self.vol), {}
        for w in weeks:
            for s in scenarios:
                st_, lab_, vol, info = self._frame_state(s, w)
                tr = slab_traces(st_, lab_, vol, self.um, exag=exag, style=style, step=step, nsub=nsub, cut=cut,
                                 col_range=crange)
                series[(s, w)], infos[(s, w)] = tr, info
                ztop = max(ztop, max(float(np.max(t.z)) for t in tr if len(t.z) > 1))
        zmin = -(self.base["bnd"][:, 7].max() + 250 / self.um) * self.um / 1000 * exag
        zr = (zmin, ztop + 0.05 * (ztop - zmin))

        def label(s, w):
            if s == self.OBSERVED:
                i = infos[(s, w)]
                tag = f"real scan wk {i['visit'] + week_offset:.0f}" if i["exact"] else "between real visits"
                return f"GROUND TRUTH ({tag})  |  CST {i['CST']:.0f} µm  |  fluid {i['fluid']:.2f} mm³"
            r = M.loc[(s, w)]
            return f"{self._panel_title(s)}  |  CST {r.CST_scan:.0f} µm  |  fluid {r.fluid_scan:.2f} mm³"

        # time-course strip under the 3D panels: CST and fluid of every panel, moving week marker
        PAL = {self.OBSERVED: "#f0f0f0", "actual_schedule": "#4cc38a", "monthly_anti_VEGF": "#4cc38a",
               "untreated": "#e5534b", "stop_now": "#e0a43a", "treat_and_extend": "#5aa9e6", "loading_then_PRN": "#b48ead"}
        curves = {}
        for s in scenarios:
            if s == self.OBSERVED:
                ow = np.array([o["week"] for o in self.obs]) + week_offset
                curves[s] = (ow, np.array([o["CST"] for o in self.obs]), np.array([o["fluid"] for o in self.obs]))
            else:
                g = M.loc[s].sort_index()
                curves[s] = (g.index.values + week_offset, g.CST_scan.values, g.fluid_scan.values)
        short = {self.OBSERVED: "ground truth (real scans)"}
        xmax = weeks[-1] + week_offset

        def plotly_png(w, fp):
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
            n = len(scenarios); h1 = max(n // 2, 1)
            row2 = [{"type": "xy", "colspan": h1}] + [None] * (h1 - 1)
            row2 += ([{"type": "xy", "colspan": n - h1}] + [None] * (n - h1 - 1)) if n - h1 > 0 else []
            fig = make_subplots(2, n, specs=[[{"type": "scene"}] * n, row2], row_heights=[0.78, 0.22],
                                subplot_titles=[label(s, w) for s in scenarios] + ["CST (µm)", "fluid (mm³)"][:len([r for r in row2 if r])],
                                horizontal_spacing=0.01, vertical_spacing=0.04)
            for c, s in enumerate(scenarios):
                for t in series[(s, w)]:
                    d = t.to_plotly_json(); d.update(showlegend=(c == 0), legendgroup=d.get("name"))
                    fig.add_trace(go.Mesh3d(d), 1, c + 1)
            for j, col in enumerate([1, h1 + 1][:len([r for r in row2 if r])]):
                for s in scenarios:
                    x, cst_, fl_ = curves[s]; yv = cst_ if j == 0 else fl_
                    obs_ = s == self.OBSERVED
                    fig.add_trace(go.Scatter(x=x, y=yv, mode="markers+lines" if obs_ else "lines", showlegend=False,
                                             line=dict(color=PAL.get(s, "#aaaaaa"), width=1 if obs_ else 3, dash="dot" if obs_ else None),
                                             marker=dict(size=6)), 2, col)
                fig.add_vline(x=w + week_offset, line=dict(color="#ffffff", width=2), row=2, col=col)
                fig.update_xaxes(range=[week_offset, xmax], color="#cccccc", gridcolor="#333", row=2, col=col)
                fig.update_yaxes(color="#cccccc", gridcolor="#333", row=2, col=col)
            scene = dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False, range=list(zr)),
                         aspectmode="manual", aspectratio=dict(x=1, y=0.97, z=max(zr[1] - zr[0], 0.6) / 6),
                         camera=dict(eye=dict(x=1.05, y=-1.15, z=0.72)))
            fig.update_layout(**{("scene" if c == 0 else f"scene{c + 1}"): scene for c in range(len(scenarios))})
            fig.update_layout(width=width, height=height, paper_bgcolor="rgb(12,12,16)", plot_bgcolor="rgb(18,18,24)", font=dict(color="#e8e8e8", size=15),
                              title=dict(text=f"{title} — week {w + week_offset:.0f}", x=0.02, font=dict(size=24)),
                              legend=dict(bgcolor="rgba(0,0,0,0.3)", font=dict(size=13)), margin=dict(l=10, r=10, t=90, b=10))
            fig.write_image(fp)

        def mpl_png(w, fp):
            import matplotlib.pyplot as plt
            from matplotlib.colors import LinearSegmentedColormap, to_rgb
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection
            fig = plt.figure(figsize=(width / 100, height / 100), dpi=100, facecolor=(0.05, 0.05, 0.07))
            n = len(scenarios)
            gs = fig.add_gridspec(2, 2 * n, height_ratios=[0.78, 0.22], hspace=0.08, wspace=0.0,
                                  left=0.0, right=1.0, bottom=0.07, top=0.9)
            for j, (sl, what) in enumerate(((slice(0, n), "CST (µm)"), (slice(n, 2 * n), "fluid (mm³)"))):
                a2 = fig.add_subplot(gs[1, sl]); a2.set_facecolor((0.08, 0.08, 0.1))
                pos = a2.get_position(); a2.set_position([pos.x0 + 0.04, pos.y0, pos.width - 0.06, pos.height])
                for s in scenarios:
                    x, cst_, fl_ = curves[s]; yv = cst_ if j == 0 else fl_
                    if s == self.OBSERVED:
                        a2.plot(x, yv, "o:", color=PAL[s], ms=4, lw=1, label=short[s])
                    else:
                        a2.plot(x, yv, "-", color=PAL.get(s, "#aaaaaa"), lw=2.5, label=self._panel_title(s))
                a2.axvline(w + week_offset, color="white", lw=1.5)
                a2.set_xlim(week_offset, xmax); a2.set_ylabel(what, color="#dddddd")
                a2.tick_params(colors="#bbbbbb", labelsize=9); a2.grid(color="#333333", lw=0.5)
                for sp in a2.spines.values(): sp.set_color("#444444")
                if j == 0:
                    a2.legend(fontsize=9, facecolor=(0.1, 0.1, 0.12), labelcolor="#dddddd", edgecolor="#444444", loc="upper right")
                a2.set_xlabel("week", color="#bbbbbb", fontsize=9)
            for c, s in enumerate(scenarios):
                ax = fig.add_subplot(gs[0, 2 * c:2 * c + 2], projection="3d", facecolor=(0.05, 0.05, 0.07))
                ax.computed_zorder = False           # draw order = add order: tissue first, fluid on top
                polys, cols, fpolys = [], [], []     # ONE slab collection -> matplotlib depth-sorts every slab face together
                for t in series[(s, w)]:
                    v = np.stack([np.asarray(t.x, float), np.asarray(t.y, float), np.asarray(t.z, float)], 1)
                    f = np.stack([np.asarray(t.i, int), np.asarray(t.j, int), np.asarray(t.k, int)], 1)
                    if len(f) < 2: continue
                    if t.intensity is not None:
                        base = SLAB_COLORS.get(t.name, "#cccccc") if style != "oct" else "#8c8c8c"
                        cmap = LinearSegmentedColormap.from_list("l", [(0.05, 0.04, 0.04), to_rgb(base), (1, 0.98, 0.92)])
                        cols.append(cmap(np.asarray(t.intensity, float)[f].mean(1)))
                    else:
                        fpolys.append(v[f]); continue
                    polys.append(v[f])
                ax.add_collection3d(Poly3DCollection(np.concatenate(polys), facecolors=np.concatenate(cols),
                                                     linewidths=0, antialiased=False))
                if fpolys and fluid_xray:            # fluid seen through the tissue, shaded by face orientation
                    fp_ = np.concatenate(fpolys)
                    nrm = np.cross(fp_[:, 1] - fp_[:, 0], fp_[:, 2] - fp_[:, 0])
                    shade = 0.55 + 0.45 * np.abs(nrm[:, 2]) / (np.linalg.norm(nrm, axis=1) + 1e-9)
                    fc = np.clip(np.array(to_rgb("#19c3e6"))[None] * shade[:, None] + 0.08, 0, 1)
                    ax.add_collection3d(Poly3DCollection(fp_, facecolors=np.c_[fc, np.full(len(fc), 0.92)],
                                                         linewidths=0, antialiased=False))
                ax.set_xlim(-3, 3); ax.set_ylim(-2.9, 2.9); ax.set_zlim(*zr)
                ax.set_box_aspect((6, 5.8, max(zr[1] - zr[0], 0.6)), zoom=1.2)     # true proportions (depth x exag)
                ax.view_init(elev=27, azim=-48); ax.set_axis_off()
                ax.set_title(label(s, w), color="#e8e8e8", fontsize=13, pad=-8)
            fig.suptitle(f"{title} — week {w + week_offset:.0f}", color="#e8e8e8", fontsize=18, x=0.02, ha="left")
            fig.savefig(fp, facecolor=fig.get_facecolor()); plt.close(fig)

        # 2) render frames
        use = engine
        if engine in ("auto", "plotly"):
            try:
                plotly_png(weeks[0], tmp / "probe.png"); use = "plotly"
            except Exception as e:
                if engine == "plotly":
                    raise
                print("plotly/kaleido image export unavailable -> matplotlib renderer:", str(e)[:120]); use = "mpl"
        frames = []
        for n, w in enumerate(weeks):
            fp = tmp / f"f{n:04d}.png"
            (plotly_png if use == "plotly" else mpl_png)(w, fp)
            frames.append(imageio.imread(fp)[..., :3])
        # 3) encode
        try:
            if out_path.suffix.lower() != ".mp4":
                raise ValueError
            imageio.mimsave(out_path, frames, fps=fps, macro_block_size=8)
        except Exception:
            out_path = out_path.with_suffix(".gif")
            imageio.mimsave(out_path, frames, duration=1.0 / fps, loop=0)
        return out_path

    def export_obj(self, out_dir, name, week, step=2):
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        st, lab = self.state(name, week)
        files = []
        for k, bname in enumerate(BOUNDARIES):
            v, f = surface_to_mesh(*surface_xyz(st["bnd"][:, k], self.um, step))
            fp = out_dir / f"{name}_wk{week}_{bname.replace('/', '-')}.obj"; write_obj(fp, v, f); files.append(fp)
        fm = fluid_mesh(lab, self.um)
        if fm is not None:
            fp = out_dir / f"{name}_wk{week}_fluid.obj"; write_obj(fp, *fm); files.append(fp)
        return files
