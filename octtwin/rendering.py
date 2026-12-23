"""3D surfaces, OCT-textured layer slabs, Plotly traces and OBJ export (Phase 4)."""
import numpy as np

from .config import BOUNDARIES, CFG, FLUID, LAYERS
from .features import geometry


SURF_COLORS = {"ILM": "#e6c229", "IPL/INL": "#f17105", "OPL/ONL": "#d11149", "OS/RPE": "#6610f2", "BM": "#1a8fe3"}


def surface_xyz(b, um_px, step=4):
    """Boundary (N,W) rows -> plotly surface arrays in mm (depth exaggerated by 1 mm per 250 µm)."""
    N, W = b.shape
    X, Y = geometry(N, W)
    Z = -b * um_px / 250.0
    return X[:, ::step], Y[:, ::step], Z[:, ::step]


def fluid_mesh(lab, um_px, ds=2):
    """Marching cubes on the fluid label -> (verts (mm), faces) or None."""
    from skimage.measure import marching_cubes
    vol = (lab[:, ::ds, ::ds] == FLUID).astype(np.float32)
    if vol.sum() < 20:
        return None
    vol = np.pad(vol, 1)
    N, H, W = lab.shape
    sp = (CFG["SCAN_SPAN_MM"] / max(N - 1, 1), ds * um_px / 250.0, ds * CFG["LATERAL_MM"] / W)
    v, f, _, _ = marching_cubes(vol, 0.5, spacing=sp)
    v = v - np.array(sp)                      # undo padding
    x = v[:, 2] - CFG["LATERAL_MM"] / 2
    y = v[:, 0] - CFG["SCAN_SPAN_MM"] / 2
    z = -v[:, 1]
    return np.stack([x, y, z], 1), f


def plotly_traces(st, lab, um_px, step=4, show=("ILM", "OPL/ONL", "OS/RPE", "BM")):
    import plotly.graph_objects as go
    tr = []
    for name in show:
        k = BOUNDARIES.index(name)
        X, Y, Z = surface_xyz(st["bnd"][:, k], um_px, step)
        X, Y, Z = (np.round(a, 3).astype(np.float32) for a in (X, Y, Z))     # keeps the HTML small
        tr.append(go.Surface(x=X, y=Y, z=Z, name=name, showscale=False, opacity=0.55 if name != "BM" else 0.9,
                             colorscale=[[0, SURF_COLORS[name]], [1, SURF_COLORS[name]]]))
    fm = fluid_mesh(lab, um_px, ds=4)
    if fm is None:
        tr.append(go.Mesh3d(x=[0], y=[0], z=[0], i=[0], j=[0], k=[0], name="fluid", opacity=0))
    else:
        v, f = fm
        v = np.round(v, 3).astype(np.float32); f = f.astype(np.int32)
        tr.append(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                            color="#00c2d1", opacity=0.85, name="fluid (IRF+SRF)"))
    return tr


def write_obj(fp, verts, faces):
    with open(fp, "w") as fh:
        for v in verts:
            fh.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
        for f in faces:
            fh.write(f"f {f[0] + 1} {f[1] + 1} {f[2] + 1}\n")


def surface_to_mesh(X, Y, Z):
    n, m = X.shape
    v = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    idx = np.arange(n * m).reshape(n, m)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    f = np.concatenate([np.stack([a, b, c], 1), np.stack([b, d, c], 1)])
    return v, f


# ---------------------------------------------------------------------
# Textured 3D retinal slabs (terraced cut-away block, OCT reflectivity on every face)
# ---------------------------------------------------------------------
SLAB_NAMES = LAYERS + ["choroid"]
SLAB_COLORS = {"NFL": "#f6d06f", "GCL+IPL": "#e9967a", "INL": "#7fb7a4", "OPL": "#f4a261", "ONL+IS": "#5b7db1",
               "ISE+OS": "#e8d27a", "RPE": "#b5373f", "choroid": "#7a3e4f"}


def _slab_geometry(top, bot, keep, nsub):
    """One solid layer slab in index space. top/bot: (N, M) boundary rows; keep: (N-1, M-1) cells to draw.
    Returns verts (V, 3) as (slice, column, row) and triangle faces (F, 3): the top surface plus textured walls
    on every outer or cut edge (subdivided nsub times in depth so the OCT texture shows on the cut faces)."""
    N, M = top.shape
    I, J = np.meshgrid(np.arange(N), np.arange(M), indexing="ij")
    verts = [np.stack([I.ravel(), J.ravel(), top.ravel()], 1)]
    gid = np.arange(N * M).reshape(N, M)
    ci, cj = np.nonzero(keep)
    a, b, c, d = gid[ci, cj], gid[ci, cj + 1], gid[ci + 1, cj], gid[ci + 1, cj + 1]
    faces = [np.stack([a, b, c], 1), np.stack([b, d, c], 1)]
    kp = np.pad(keep, 1)                                   # kp[i+1, j+1] == keep[i, j]
    ei, ej = np.nonzero(kp[:-1, 1:-1] != kp[1:, 1:-1])      # edges (i,j)-(i,j+1)
    fi, fj = np.nonzero(kp[1:-1, :-1] != kp[1:-1, 1:])      # edges (i,j)-(i+1,j)
    P = np.concatenate([np.stack([ei, ej], 1), np.stack([fi, fj], 1)])
    Q = np.concatenate([np.stack([ei, ej + 1], 1), np.stack([fi + 1, fj], 1)])
    if len(P):
        t = np.linspace(0, 1, nsub + 1)[None]
        def column(pt):
            tp, bt = top[pt[:, 0], pt[:, 1]][:, None], bot[pt[:, 0], pt[:, 1]][:, None]
            return tp + t * (bt - tp)
        E, nv = len(P), len(verts[0])
        rep = lambda x: np.repeat(x, nsub + 1)
        verts += [np.stack([rep(P[:, 0]), rep(P[:, 1]), column(P).ravel()], 1),
                  np.stack([rep(Q[:, 0]), rep(Q[:, 1]), column(Q).ravel()], 1)]
        bp = (nv + np.arange(E)[:, None] * (nsub + 1) + np.arange(nsub)[None]).ravel()
        bq = bp + E * (nsub + 1)
        faces += [np.stack([bp, bq, bp + 1], 1), np.stack([bq, bq + 1, bp + 1], 1)]
    return np.concatenate(verts).astype(np.float32), np.concatenate(faces).astype(np.int32)


def _oct_texture(vol):
    from scipy.ndimage import gaussian_filter
    v = gaussian_filter(vol.astype(np.float32), (0.4, 0.8, 1.2))          # tame speckle for rendering
    lo, hi = np.percentile(v, (1, 99.7))
    return np.clip((v - lo) / (hi - lo + 1e-6), 0, 1) ** 0.85


def slab_meshes(st, vol, um_px, step=6, nsub=4, cut=(0.0, 0.0, 0.45), choroid_um=250.0, smooth=1.0, col_range=None):
    """Geometry + OCT intensity for every slab of a twin state. vol: the matching OCT volume (N, H, W) in [0,1].
    cut=(x0 mm, y0 mm, d mm): layer k is cut away where x > x0 + k*d and y < y0 - k*d (terraced corner).
    Returns [(name, verts_mm (V,3), faces, intensity (V,))]."""
    from scipy.ndimage import map_coordinates
    N, _, W = st["bnd"].shape
    H = vol.shape[1]
    c0, c1 = col_range or _valid_columns(vol)           # pass col_range to keep the mesh identical across frames
    cols = np.arange(c0, c1, step)
    from scipy.ndimage import gaussian_filter1d
    bnd = st["bnd"][:, :, cols]
    if smooth:                                              # display-only smoothing of jagged boundaries
        bnd = gaussian_filter1d(gaussian_filter1d(bnd, smooth, axis=0), smooth * 1.5 * 4 / step, axis=2)
        bnd = np.maximum.accumulate(bnd, axis=1)
    chor = np.minimum(bnd[:, 7] + choroid_um / um_px, H - 1)
    X, Y = geometry(N, W)
    xc = (X[:-1, cols][:, :-1] + X[1:, cols][:, 1:]) / 2
    yc = (Y[:-1, cols][:, :-1] + Y[1:, cols][:, 1:]) / 2
    tex = _oct_texture(vol)
    out = []
    for k, name in enumerate(SLAB_NAMES):
        top = bnd[:, k] if k < 7 else bnd[:, 7]
        bot = bnd[:, k + 1] if k < 7 else chor
        bot = np.maximum(bot, top + 0.5)
        keep = ~((xc > cut[0] + k * cut[2]) & (yc < cut[1] - k * cut[2]))
        v, f = _slab_geometry(top, bot, keep, nsub)
        jfull = np.minimum(cols[v[:, 1].astype(int)], W - 1)
        inten = map_coordinates(tex, [v[:, 0], np.clip(v[:, 2] + 2.0, 0, H - 1), jfull], order=1)
        inten = 0.18 + 0.82 * inten                       # brightness floor: no face renders as a black hole
        xm = (jfull - (W - 1) / 2) * CFG["LATERAL_MM"] / W
        ym = (v[:, 0] - (N - 1) / 2) * CFG["SCAN_SPAN_MM"] / max(N - 1, 1)
        out.append((name, np.stack([xm, ym, v[:, 2]], 1), f, inten.astype(np.float32)))
    return out


def _valid_columns(vol, frac=0.15):
    """Drop dark/blank lateral margins (OLIVES B-scans carry a black strip at the edge) -> (first, last+1)."""
    prof = vol.mean((0, 1))
    good = np.nonzero(prof > frac * np.median(prof))[0]
    if len(good) == 0:
        return 0, vol.shape[2]
    return int(good[0]) + 4, int(good[-1]) - 3


def _cut_fluid(lab, bnd, cut):
    """Apply the same terraced cut-away to the fluid voxels: at each A-scan, fluid inside the layers that are cut
    away there is removed, so cysts appear embedded in the cut faces instead of floating in the air."""
    N, H, W = lab.shape
    X, Y = geometry(N, W)
    K = np.zeros((N, W), int)
    for k in range(len(SLAB_NAMES)):
        K += ((X > cut[0] + k * cut[2]) & (Y < cut[1] - k * cut[2])).astype(int)
    top = np.where(K >= 8, H, np.take_along_axis(bnd, np.minimum(K, 7)[:, None, :], 1)[:, 0])
    rows = np.arange(H)[None, :, None]
    out = lab.copy()
    out[(lab == FLUID) & (rows < top[:, None, :])] = 0
    return out


def slab_traces(st, lab, vol, um_px, exag=4.0, style="tinted", fluid=True, fluid_ds=3, **kw):
    """Plotly traces: one solid, OCT-textured slab per retinal layer (+ choroid) and the fluid surface.
    style='tinted' colours each layer while keeping its OCT texture; style='oct' is pure greyscale OCT."""
    import plotly.graph_objects as go
    tr = []
    for name, v, f, inten in slab_meshes(st, vol, um_px, **kw):
        z = -v[:, 2] * um_px / 1000.0 * exag
        cs = ([[0, "rgb(8,8,8)"], [1, "rgb(250,250,250)"]] if style == "oct" else
              [[0, "rgb(12,10,10)"], [0.55, SLAB_COLORS[name]], [1, "rgb(255,250,235)"]])
        f32 = lambda a, d: np.round(a, d).astype(np.float32)
        tr.append(go.Mesh3d(x=f32(v[:, 0], 3), y=f32(v[:, 1], 3), z=f32(z, 4),
                            i=f[:, 0], j=f[:, 1], k=f[:, 2], intensity=f32(inten, 3), colorscale=cs,
                            cmin=0, cmax=1, showscale=False, name=name, showlegend=True, flatshading=False,
                            lighting=dict(ambient=0.55, diffuse=0.7, specular=0.12, roughness=0.85, fresnel=0.05),
                            lightposition=dict(x=2000, y=-3000, z=5000), hoverinfo="name"))
    if fluid:
        lab_c = _cut_fluid(lab, st["bnd"], kw.get("cut", (0.0, 0.0, 0.45)))
        c0, c1 = kw.get("col_range") or _valid_columns(vol)
        lab_c[:, :, :c0] = 0; lab_c[:, :, c1:] = 0
        fm = fluid_mesh(lab_c, um_px * exag / 4.0, ds=fluid_ds)   # fluid_mesh uses the same x4 depth convention
        if fm is None:
            tr.append(go.Mesh3d(x=[0], y=[0], z=[0], i=[0], j=[0], k=[0], name="fluid", opacity=0, showlegend=True))
        else:
            fv, ff = fm
            tr.append(go.Mesh3d(x=np.round(fv[:, 0], 3).astype(np.float32), y=np.round(fv[:, 1], 3).astype(np.float32),
                                z=np.round(fv[:, 2], 4).astype(np.float32), i=ff[:, 0].astype(np.int32), j=ff[:, 1].astype(np.int32), k=ff[:, 2].astype(np.int32), color="#19c3e6", opacity=1.0,   # opaque: no WebGL sorting holes
                                name="fluid (IRF+SRF)", showlegend=True, flatshading=False,
                                lighting=dict(ambient=0.75, diffuse=0.6, specular=0.25, roughness=0.5)))
    return tr
