"""v3.3 measured-quantity fit term -- NOT a frozen module.

The frozen endcap_sim.compute_dchi2_endcap() builds the longitudinal component
Delta chi^2_L from the TRUE vertex z of each pair:

    Delta chi^2_L = ( min_d |z - Z_d| / sigma_z )^2   (+ fixed-seed noise)

v3.3 asks whether the v3.2 result depends on this truth-based input. This wrapper
calls the unchanged frozen function with the true z replaced by the MEASURED vertex
position z_m (after any pile-up re-smearing), so that the fit term and the position
term of the tag see the same measurement. Nothing else changes: the transverse
component Delta chi^2_T, the fixed noise seeds (31, 1031), sigma_z and the disk
positions are those of the frozen module.

mode = 'true'     : z input = sample['z']   (identical to the frozen call; used for
                    the identity check G0)
mode = 'measured' : z input = sample['zm']
"""

import endcap_sim

MODES = ('true', 'measured')


def dchi2_3d(sample, mode):
    """Delta chi^2_3D of every pair in `sample`, with the chosen z input."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    s = dict(sample)
    if mode == 'measured':
        s['z'] = sample['zm']
    d, _ = endcap_sim.compute_dchi2_endcap(s)
    return d
