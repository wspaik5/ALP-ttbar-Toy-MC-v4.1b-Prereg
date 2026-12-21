"""v3.2 toy pile-up (PU) overlay — NOT a frozen module.

Applies a preregistered, toy-level pile-up degradation to samples produced by the
frozen endcap_sim.py, without modifying any frozen code.

Model (preregistration v3.2, linear in mu_PU, strength multiplier s):
  (1) sigma_z inflation : sz_PU^2 = sz^2 * (1 + A_SZ * s * mu/MU_REF),  A_SZ = 1.25
                          -> sz_PU = 1.5 * sz at mu = 200, s = 1
  (2) z_m re-smearing   : zm_PU = zm + u_z * sqrt(sz_PU^2 - sz^2),  u_z ~ N(0,1)
  (3) Delta chi^2_3D    : frozen compute_dchi2_endcap evaluated with sz_PU, then
                          dchi2_PU = max(0, dchi2 + tau * u_chi),
                          tau^2 = tau0^2 * s * mu/MU_REF,  u_chi ~ N(0,1)
                          tau0 = median Delta chi^2_3D of base conversions at mu = 0
                          (same seed).
Common random numbers: u_z, u_chi are drawn once per sample and reused for every
(mu, s) configuration, so the mu-dependence is not masked by fresh noise.
At mu = 0 the overlay is the identity (closure with v3.1).

mu_PU is a nominal toy label; it is not calibrated to any real detector's pile-up.
"""

import numpy as np

MU_REF = 200.0
A_SZ = 1.25


def draw_pu_normals(n, seed):
    """Standard-normal draws (u_z, u_chi) for one sample, fixed per seed."""
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0, n), rng.normal(0.0, 1.0, n)


def sz_factor(mu, s):
    """sz_PU / sz (dimensionless)."""
    return np.sqrt(1.0 + A_SZ * s * mu / MU_REF)


def apply_position(sample, mu, s, u_z):
    """Return a shallow copy of `sample` with inflated sz and re-smeared zm."""
    out = dict(sample)
    if mu == 0:
        return out
    sz = sample['sz']
    sz_pu = sz * sz_factor(mu, s)
    out['sz'] = sz_pu
    out['zm'] = sample['zm'] + u_z * np.sqrt(sz_pu ** 2 - sz ** 2)
    return out


def apply_fit_noise(dchi2, mu, s, tau0, u_chi):
    """Add PU noise to Delta chi^2_3D (clipped at 0, frozen-module convention)."""
    if mu == 0:
        return dchi2
    tau = tau0 * np.sqrt(s * mu / MU_REF)
    d = np.where(np.isfinite(dchi2), dchi2, 0.0)
    return np.maximum(0.0, d + tau * u_chi)
