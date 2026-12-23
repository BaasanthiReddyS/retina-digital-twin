"""Progression model: PCA latent state + neural ODE driven by drug PK/PD (Phase 3)."""
import math

import numpy as np
import torch
import torch.nn as nn


class MapCodec:
    """Standardise thickness maps and compress with PCA (fit on training eyes only)."""

    def fit(self, maps, k=32):
        X = maps.reshape(len(maps), -1).astype(np.float64)
        self.mu = X.mean(0)
        self.sd = maps.reshape(len(maps), maps.shape[1], -1).std((0, 2)) + 1.0   # per channel
        self.shape = maps.shape[1:]
        Xs = (X - self.mu) / np.repeat(self.sd, X.shape[1] // len(self.sd))
        U, S, Vt = np.linalg.svd(Xs, full_matrices=False)
        k = min(k, len(S))
        self.V = Vt[:k]
        self.zs = S[:k] / np.sqrt(len(X))      # latent scale -> whitened latents
        self.evr = (S[:k] ** 2) / (S ** 2).sum()
        return self

    def _sdvec(self):
        return np.repeat(self.sd, int(np.prod(self.shape[1:])))

    def encode(self, maps):
        X = maps.reshape(len(maps), -1)
        return ((X - self.mu) / self._sdvec()) @ self.V.T / self.zs

    def decode(self, z):
        X = (np.asarray(z) * self.zs) @ self.V * self._sdvec() + self.mu
        return X.reshape((len(X),) + tuple(self.shape))

    def state_dict(self):
        return {k: getattr(self, k) for k in ("mu", "sd", "shape", "V", "zs", "evr")}

    def load_state_dict(self, d):
        for k, v in d.items():
            setattr(self, k, np.asarray(v) if k != "shape" else tuple(v))
        return self


def drug_level(t, inj_times, log_tau, log_ec50=None):
    """Drug effect u(t) in [0,1) at times t (B,T) from injections (B,K, NaN padded).
    c(t) = sum_i 2^(-(t - t_i)/tau) for t > t_i ;  u = c / (c + EC50)   (Emax model)."""
    tau = torch.exp(log_tau)
    ec50 = torch.exp(log_ec50) if log_ec50 is not None else 1.0
    dt = t[:, :, None] - inj_times[:, None, :]
    valid = (dt > 0) & torch.isfinite(dt)
    c = torch.where(valid, torch.exp(-math.log(2) * torch.nan_to_num(dt, nan=0.0).clamp(min=0) / tau),
                    torch.zeros_like(dt)).sum(-1)
    return c / (c + ec50)


if torch is not None:
    class TwinODE(nn.Module):
        """Indirect-response PK/PD digital twin (time in weeks):

            dz/dt = k * ( z_ss + u(t) * Delta(z_ss, s) - z )  +  r(z, s)

        z_ss : the eye's untreated state (its pre-treatment baseline scan)
        Delta: shift of the steady state at full drug effect (learned, depends on the eye)
        k    : per-latent response rates (1/week)  -> how fast the retina follows the drug level
        u(t) : drug effect from the injection history (half-life tau, EC50 learned)
        r    : small residual drift (chronic changes such as atrophy), heavily regularised
        Without drug (u -> 0) the eye relaxes back towards z_ss: untreated DME persists / recurs,
        with the speed learned from the rebounds seen when injection intervals were extended.
        v3: Delta is LINEAR in (z_ss, s) with an L2 penalty (lin_delta=True). With ~45 training eyes this is
        far more data-efficient than an MLP (patient-grouped CV: R² of CST change 0.39 vs 0.20; beats the
        cohort-mean curve significantly, p=0.009 vs p=0.09)."""

        version = 3

        def __init__(self, zdim=32, sdim=4, hid=128, tau0_wk=4.0, k0=0.15, lin_delta=True):
            super().__init__()
            mlp = lambda: nn.Sequential(nn.Linear(zdim + sdim, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(),
                                        nn.Linear(hid, zdim))
            self.delta, self.f = mlp(), mlp()
            self.log_tau = nn.Parameter(torch.tensor(math.log(tau0_wk)))
            self.log_ec50 = nn.Parameter(torch.tensor(0.0))
            p0 = (k0 - 0.005) / 0.9
            self.raw_k = nn.Parameter(torch.full((zdim,), math.log(p0 / (1 - p0))))
            self.bcva_head = nn.Sequential(nn.Linear(zdim + sdim, 64), nn.SiLU(), nn.Linear(64, 1))
            self.scale_f = 0.02
            for m in (self.f[-1], self.delta[-1]):
                nn.init.zeros_(m.bias); nn.init.normal_(m.weight, std=1e-3)
            if lin_delta:
                self.delta = nn.Sequential(nn.Linear(zdim + sdim, zdim))
                nn.init.zeros_(self.delta[0].weight); nn.init.zeros_(self.delta[0].bias)

        @property
        def k(self):                                   # (0.005, 0.905) per week -> RK4-stable for dt <= 2
            return 0.005 + 0.9 * torch.sigmoid(self.raw_k)

        def drug(self, tt):
            return drug_level(tt, self._inj, self.log_tau, self.log_ec50)

        def deriv(self, z, s, u, zss, dlt, kk=None):
            kk = self.k if kk is None else kk
            return kk * (zss + u[:, None] * dlt - z) + self.scale_f * self.f(torch.cat([z, s], -1))

        def full_drug_shift(self, zss, s):
            return self.delta(torch.cat([zss, s], -1))

        def rollout(self, z0, s, t0, n_steps, inj_times, dt=1.0, treated=True, z_ss=None, gain=None, kscale=None):
            """RK4 from absolute time t0 (B,) for n_steps of dt weeks. Returns (B, n_steps+1, zdim).
            z_ss defaults to z0 (the scan is assumed to be treatment-naive).
            gain / kscale (B,) : per-eye personalisation of the drug response size and speed (default 1)."""
            zss = z0 if z_ss is None else z_ss
            dlt = self.full_drug_shift(zss, s)
            if gain is not None:
                dlt = dlt * gain[:, None]
            kk = self.k[None, :] * (kscale[:, None] if kscale is not None else 1.0)
            kk = kk.clamp(max=0.95)                       # RK4 stability for dt <= 2
            zs, z = [z0], z0
            for i in range(n_steps):
                ta = t0 + i * dt
                tt = torch.stack([ta, ta + dt / 2, ta + dt], 1)
                u = drug_level(tt, inj_times, self.log_tau, self.log_ec50) if treated else torch.zeros_like(tt)
                k1 = self.deriv(z, s, u[:, 0], zss, dlt, kk)
                k2 = self.deriv(z + dt / 2 * k1, s, u[:, 1], zss, dlt, kk)
                k3 = self.deriv(z + dt / 2 * k2, s, u[:, 1], zss, dlt, kk)
                k4 = self.deriv(z + dt * k3, s, u[:, 2], zss, dlt, kk)
                z = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                zs.append(z)
            return torch.stack(zs, 1)

        def bcva(self, z, s):
            return self.bcva_head(torch.cat([z, s], -1)).squeeze(-1)


N_STATIC = 4


def static_covariates(disease, bcva0, arm=None):
    """s = [is_DME, baseline BCVA (letters, scaled), has_bcva, macular laser (GILA arm)]."""
    has = 0.0 if bcva0 is None or not np.isfinite(bcva0) else 1.0
    b = (bcva0 - 65.0) / 15.0 if has else 0.0
    return np.array([1.0 if disease == "DME" else 0.0, b, has, 1.0 if arm == "G" else 0.0], np.float32)


def load_twin(fp, device="cpu"):
    ck = torch.load(fp, map_location=device, weights_only=False)
    codec = MapCodec().load_state_dict(ck["codec"])
    if ck.get("model_version", 1) != TwinODE.version:
        raise ValueError("twin_model.pt was trained with an older model version — re-run Phase 3")
    models = []
    for sd in ck["models"]:
        m = TwinODE(**ck["model_kwargs"]).to(device)
        m.load_state_dict(sd); m.eval(); models.append(m)
    return codec, models, ck


def _inj_tensor(inj, device):
    t = torch.tensor([list(inj) if len(inj) else [np.nan]], dtype=torch.float32, device=device)
    return torch.where(t == 0, torch.full_like(t, 1e-3), t)             # injection at t=0 acts after the scan


def personalize_eye(models, codec, maps0, s, obs_weeks, obs_maps, inj_schedule, prior_inj=(), device="cpu",
                    steps=200, lam=0.3, lr=0.05):
    """Data assimilation: fit two per-eye numbers for every ensemble member -- the size (gain) and the speed
    (kscale) of this eye's drug response -- to its observed follow-up scans. A log-normal prior (lam) keeps them
    near 1 so that one or two follow-ups cannot push the model to extremes. Returns [(gain, kscale), ...]."""
    z0 = torch.tensor(codec.encode(maps0[None]), dtype=torch.float32, device=device)
    zobs = torch.tensor(codec.encode(np.asarray(obs_maps)), dtype=torch.float32, device=device)
    sv = torch.tensor(s[None], dtype=torch.float32, device=device)
    injt = _inj_tensor(list(prior_inj) + list(inj_schedule), device)
    wk = [int(round(w)) for w in obs_weeks]
    out = []
    for m in models:
        for p in m.parameters():
            p.requires_grad_(False)
        lg = torch.zeros(1, device=device, requires_grad=True)
        lk = torch.zeros(1, device=device, requires_grad=True)
        opt = torch.optim.Adam([lg, lk], lr=lr)
        for _ in range(steps):
            zt = m.rollout(z0, sv, torch.zeros(1, device=device), max(wk), injt, dt=1.0,
                           gain=lg.exp(), kscale=lk.exp())[0]
            loss = (zt[wk] - zobs).pow(2).mean() + lam * (lg.pow(2) + lk.pow(2)).sum()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                lg.clamp_(-1.5, 1.5); lk.clamp_(-1.5, 1.5)
        for p in m.parameters():
            p.requires_grad_(True)
        out.append((float(lg.exp()), float(lk.exp())))
    return out


def simulate(models, codec, maps0, s, weeks, inj_schedule, prior_inj=(), device="cpu", treated=True, maps_ss=None,
             pers=None):
    """Simulate an eye from its scan for `weeks` weeks.
    inj_schedule: injection times (weeks, relative to the scan; 0 = right after the scan).
    prior_inj: earlier injections, negative times.  maps_ss: untreated-state maps (default: the scan itself).
    Returns maps (E, weeks+1, C, gh, gw) clipped >= 0, bcva (E, weeks+1)."""
    z0 = torch.tensor(codec.encode(maps0[None]), dtype=torch.float32, device=device)
    zss = z0 if maps_ss is None else torch.tensor(codec.encode(maps_ss[None]), dtype=torch.float32, device=device)
    sv = torch.tensor(s[None], dtype=torch.float32, device=device)
    inj = list(prior_inj) + list(inj_schedule)
    injt = _inj_tensor(inj, device)
    outs, bc = [], []
    with torch.no_grad():
        for mi, m in enumerate(models):
            g = k = None
            if pers is not None:
                g = torch.tensor([pers[mi][0]], device=device); k = torch.tensor([pers[mi][1]], device=device)
            zt = m.rollout(z0, sv, torch.zeros(1, device=device), int(weeks), injt, treated=treated, z_ss=zss,
                           gain=g, kscale=k)[0]
            outs.append(np.maximum(codec.decode(zt.cpu().numpy()), 0))
            bc.append(m.bcva(zt, sv.expand(len(zt), -1)).cpu().numpy() * 15 + 65)
    return np.stack(outs), np.stack(bc)


def make_schedules(horizon=52):
    """Standard dosing scenarios, generated out to the simulation horizon (weeks).
    treat_and_extend: 3 monthly loading doses, then +2 weeks per interval up to every 12 weeks.
    loading_then_PRN: the marker "PRN" -> DigitalTwin.run builds the eye's own schedule with DigitalTwin.prn_schedule
    (3 monthly loading doses, then re-treat at a 4-weekly visit when predicted CST has worsened by >= 10 % from its best)."""
    h = int(horizon)
    tae, t, gap = [0, 4, 8], 8, 4
    while True:
        gap = min(gap + 2, 12); t += gap
        if t > h: break
        tae.append(t)
    return {"untreated": [], "monthly_anti_VEGF": list(range(0, h + 1, 4)),
            "treat_and_extend": tae, "loading_then_PRN": "PRN"}


SCHEDULES = make_schedules(52)
