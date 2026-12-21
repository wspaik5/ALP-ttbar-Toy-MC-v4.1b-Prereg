"""v4.1 longitudinal fit-term variants -- NOT a frozen module.

The frozen endcap_sim.compute_dchi2_endcap() returns Delta chi^2_3D = Delta chi^2_T + Delta chi^2_L,
with Delta chi^2_L = (min_d |z - Z_d| / sigma_z)^2 plus fixed-seed noise. v4.1 asks whether the
longitudinal term accounts for the ordering of the position-only and the full tag in the simplified
VELO geometry. This module re-implements the frozen function line by line and changes only the
longitudinal term:

  L0 : as published (identical to the frozen function; checked bit for bit in G0, G1 and the tests)
  L1 : Delta chi^2_L removed (Delta chi^2_3D = Delta chi^2_T, transverse noise unchanged)
  L2 : the band distance entering Delta chi^2_L capped at D_CAP = 6.25 mm (half the module spacing)
       before division by sigma_z; noise formula unchanged

Everything else -- the transverse term, the noise seeds (31, 1031), sigma_z, the band positions
(read from endcap_sim.DISK_Z at call time) and the fit-success flag -- is that of the frozen module.
install(variant) replaces endcap_sim.compute_dchi2_endcap in the calling process, so every published
caller (run_v33 make_context, fitterm_v33.dchi2_3d, run_v35.tag_arrays) uses the variant.
"""
import numpy as np
import endcap_sim

VARIANTS = ('L0', 'L1', 'L2')
D_CAP = 6.25                                    # mm, half the 12.5 mm module spacing
ORIGINAL = endcap_sim.compute_dchi2_endcap      # the frozen function, kept for identity checks
_STATE = {'variant': 'L0'}


def dchi2_variant(sig_or_conv, variant='L0', eta_ref=None, seed_T=31, seed_L=1031):
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    es = endcap_sim
    rng_T = np.random.default_rng(seed_T)
    rng_L = np.random.default_rng(seed_L)
    e1 = sig_or_conv['e1']
    e2 = sig_or_conv['e2']
    n = len(e1)
    dphi = np.arctan2(e1[:, 1], e1[:, 0]) - np.arctan2(e2[:, 1], e2[:, 0])
    alpha_T = np.abs(np.angle(np.exp(1j * dphi)))
    pt1 = np.hypot(e1[:, 0], e1[:, 1])                       # kept for line-by-line parity
    pt2 = np.hypot(e2[:, 0], e2[:, 1])
    p1 = np.linalg.norm(e1, axis=1)
    p2 = np.linalg.norm(e2, axis=1)
    sig_alpha = np.sqrt(2) * np.sqrt(es.ANG_RES_PIXEL**2 + (es.MS_TERM / np.minimum(p1, p2))**2)
    dchi2_T = (alpha_T / sig_alpha)**2
    noise_T = rng_T.normal(0, 1, n)
    dchi2_T_meas = np.maximum(0, dchi2_T + 2 * np.sqrt(np.maximum(dchi2_T, 1)) * noise_T)
    z = sig_or_conv['z']
    sz = sig_or_conv['sz']
    if variant == 'L2':
        dmin = np.abs(z[:, None] - es.DISK_Z[None, :]).min(axis=1)
        min_dist = np.minimum(dmin, D_CAP) / sz
    else:
        d_to_disk = np.abs(z[:, None] - es.DISK_Z[None, :]) / sz[:, None]
        min_dist = d_to_disk.min(axis=1)
    dchi2_L = min_dist**2
    noise_L = rng_L.normal(0, 1, n)
    dchi2_L_meas = np.maximum(0, dchi2_L + 2 * np.sqrt(np.maximum(dchi2_L, 1)) * noise_L)
    if variant == 'L1':
        dchi2_3D = dchi2_T_meas.copy()
    else:
        dchi2_3D = dchi2_T_meas + dchi2_L_meas
    ok_alp = np.isfinite(dchi2_3D) & (p1 > 0.5) & (p2 > 0.5)
    return dchi2_3D, ok_alp


def _installed(sig_or_conv, *a, **k):
    return dchi2_variant(sig_or_conv, _STATE['variant'], *a, **k)


def install(variant):
    """Use `variant` for every call of endcap_sim.compute_dchi2_endcap in this process.
    L0 restores the frozen function object itself."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    _STATE['variant'] = variant
    endcap_sim.compute_dchi2_endcap = ORIGINAL if variant == 'L0' else _installed
    return state()


def state():
    f = endcap_sim.compute_dchi2_endcap
    return dict(variant=_STATE['variant'], frozen_function=(f is ORIGINAL), d_cap=D_CAP)
