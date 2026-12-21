"""ALP-ttbar Toy MC v4.0 -- simplified Run 3 LHCb VELO Upgrade I material geometry.

NOT a frozen module. This file changes only the material geometry seen by the toy:
the list of material bands (z centre, X/X0, half-width) along the fixed-eta line of
flight, and the fiducial z range. It does so by replacing module-level attributes of
the unchanged frozen and published modules at run time; no frozen or published file
is edited.

Line-of-flight band model (eta_ref = 2.0, unchanged)
  The toy places every vertex on the line r = z / sinh(eta_ref) from the nominal
  interaction point (z = 0). A material element is represented by the z interval in
  which this line crosses it.

  * Modules. Station z positions are those of LHCb-PUB-2019-008, Table 2 (C side at
    12.5 + 25k mm, A side at 25k mm, k >= 0, for z > 0). The line crosses a module when
    r lies between the inner edge of the active silicon (5.1 mm) and 5.1 + 43 mm
    (one ~43 mm sensor tile); at eta = 2 this is 18.5 mm <= z <= 174.1 mm, i.e. the
    twelve modules at z = 25, 37.5, ..., 162.5 mm.
    X/X0 per module at normal incidence: 200 um sensor + 200 um ASIC + 500 um
    microchannel substrate, all Si (X0 = 93.7 mm) = 0.961%. The toy has no azimuthal
    dependence while each detector half covers about half of the azimuth, so each
    module band carries half of this: 0.480%. Half-width 0.65 mm (stack of
    front tile + substrate + back tile, ~1.3 mm).
  * RF foil. Aluminium alloy, nominal 250 um (X0 = 88.97 mm). The line leaves the
    beam volume through the foil at r between 3.5 mm (foil inner radius) and 5.0 mm
    (just inside the first active pixel), i.e. z = 12.7-18.1 mm: one band at the
    centre of this interval with half-width equal to half its length. The foil surface
    is taken parallel to the beam, so the path length is t * cosh(eta) = 0.94 mm,
    1.057% X0. The frozen generator multiplies every band by 1/tanh(eta_ref) (oblique
    incidence on a plane perpendicular to the beam); the foil entry is therefore
    1.057% * tanh(eta_ref) so that the generated path equals 1.057%.
  * The generator and the tag use the same 13 bands (no service bands).
  * Fiducial range Z_LO-Z_HI = 10-180 mm (flat signal prior of the tag and the base
    selection), covering the foil and all twelve crossed modules.
  The material scale f = 0.25 (E3), the resolutions, the B field and all kinematics
  of the frozen generator are unchanged.

Attributes replaced by apply(geom)
  endcap_sim : DISKS, DISK_Z, DISK_X0 (= X0 * F_MAT), DISK_HW, Z_LO, Z_HI
  mtag_v24   : DISKS, Z_LO, Z_HI, default argument of p_conv
  run_v32    : BAND_Z, D_BAND
  run_v36    : BAND_Z, BAND_H
apply(REFERENCE) restores the published geometry exactly (checked by state()).
"""
import numpy as np

ETA_REF = 2.0
SINH = float(np.sinh(ETA_REF))
X0_SI_MM, X0_AL_MM = 93.7, 88.97

# ── VELO parameters (sources in the pre-registration, Sec. 2) ──
R_ACTIVE_IN = 5.1          # mm, inner edge of the active silicon
TILE_LEN = 43.0            # mm, one sensor tile
R_FOIL_IN, R_FOIL_OUT = 3.5, 5.0
T_FOIL = 0.25              # mm
T_SENSOR, T_ASIC, T_SUBSTRATE = 0.20, 0.20, 0.50   # mm
PHI_SHARE = 0.5
HW_MODULE = 0.65           # mm

MODULE_X0 = (T_SENSOR + T_ASIC + T_SUBSTRATE) / X0_SI_MM          # 0.961 %
MODULE_BAND_X0 = PHI_SHARE * MODULE_X0                             # 0.480 %
FOIL_PATH_X0 = T_FOIL * np.cosh(ETA_REF) / X0_AL_MM                # 1.057 %
FOIL_BAND_X0 = FOIL_PATH_X0 * np.tanh(ETA_REF)                     # entry so that generated = 1.057 %

Z_MOD_LO = R_ACTIVE_IN * SINH
Z_MOD_HI = (R_ACTIVE_IN + TILE_LEN) * SINH
_STATIONS = sorted([25.0 * k for k in range(0, 40)] + [12.5 + 25.0 * k for k in range(0, 40)])
MODULE_Z = [z for z in _STATIONS if Z_MOD_LO <= z <= Z_MOD_HI]
Z_FOIL_LO, Z_FOIL_HI = R_FOIL_IN * SINH, R_FOIL_OUT * SINH

VELO_BANDS = sorted([(0.5 * (Z_FOIL_LO + Z_FOIL_HI), float(FOIL_BAND_X0), 0.5 * (Z_FOIL_HI - Z_FOIL_LO))] +
                    [(float(z), float(MODULE_BAND_X0), HW_MODULE) for z in MODULE_Z], key=lambda b: b[0])
VELO = dict(name='VELO', gen=VELO_BANDS, tag=VELO_BANDS, z_lo=10.0, z_hi=180.0)

REFERENCE = None     # filled by capture() from the unchanged modules


def _mods():
    import endcap_sim, mtag_v24, run_v32_prereg as v32, run_v36_prereg as R36
    return endcap_sim, mtag_v24, v32, R36


def capture():
    """Record the published geometry from the unchanged modules (call before any apply)."""
    global REFERENCE
    es, mt, v32, R36 = _mods()
    if REFERENCE is None:
        REFERENCE = dict(name='REFERENCE', gen=[tuple(d) for d in es.DISKS], tag=[tuple(d) for d in mt.DISKS],
                         z_lo=float(es.Z_LO), z_hi=float(es.Z_HI),
                         _snapshot=state())
    return REFERENCE


def apply(geom):
    es, mt, v32, R36 = _mods()
    gen, tag = [tuple(d) for d in geom['gen']], [tuple(d) for d in geom['tag']]
    es.DISKS = gen
    es.DISK_Z = np.array([d[0] for d in gen], float)
    es.DISK_X0 = np.array([d[1] for d in gen], float) * es.F_MAT
    es.DISK_HW = np.array([d[2] for d in gen], float)
    es.Z_LO, es.Z_HI = geom['z_lo'], geom['z_hi']
    mt.DISKS = tag
    mt.Z_LO, mt.Z_HI = geom['z_lo'], geom['z_hi']
    mt.p_conv.__defaults__ = (tag,)
    v32.BAND_Z = np.array(sorted([d[0] for d in tag]))
    v32.D_BAND = float(np.diff(v32.BAND_Z).min() / 2.0)
    R36.BAND_Z = np.array([d[0] for d in tag])
    R36.BAND_H = np.array([d[2] for d in tag])
    return state()


def state():
    """Everything apply() touches, as plain Python values (for exact comparison)."""
    es, mt, v32, R36 = _mods()
    return dict(es_disks=[tuple(map(float, d)) for d in es.DISKS], es_z=es.DISK_Z.tolist(),
                es_x0=es.DISK_X0.tolist(), es_hw=es.DISK_HW.tolist(), es_zlo=float(es.Z_LO), es_zhi=float(es.Z_HI),
                mt_disks=[tuple(map(float, d)) for d in mt.DISKS], mt_zlo=float(mt.Z_LO), mt_zhi=float(mt.Z_HI),
                mt_pconv_default=[tuple(map(float, d)) for d in mt.p_conv.__defaults__[0]],
                v32_band_z=v32.BAND_Z.tolist(), v32_d_band=float(v32.D_BAND),
                r36_band_z=R36.BAND_Z.tolist(), r36_band_h=R36.BAND_H.tolist())


def expected_state(geom):
    es, _, _, _ = _mods()
    gen, tag = geom['gen'], geom['tag']
    bz = sorted(float(d[0]) for d in tag)
    return dict(es_disks=[tuple(map(float, d)) for d in gen], es_z=[float(d[0]) for d in gen],
                es_x0=(np.array([d[1] for d in gen], float) * es.F_MAT).tolist(), es_hw=[float(d[2]) for d in gen],
                es_zlo=float(geom['z_lo']), es_zhi=float(geom['z_hi']),
                mt_disks=[tuple(map(float, d)) for d in tag], mt_zlo=float(geom['z_lo']), mt_zhi=float(geom['z_hi']),
                mt_pconv_default=[tuple(map(float, d)) for d in tag],
                v32_band_z=bz, v32_d_band=float(np.diff(bz).min() / 2.0),
                r36_band_z=[float(d[0]) for d in tag], r36_band_h=[float(d[2]) for d in tag])


def summary():
    return dict(eta_ref=ETA_REF, module_z_mm=MODULE_Z, module_x0_pct=100 * MODULE_X0,
                module_band_x0_pct=100 * MODULE_BAND_X0, module_hw_mm=HW_MODULE,
                foil_path_x0_pct=100 * FOIL_PATH_X0, foil_band_entry_x0_pct=100 * FOIL_BAND_X0,
                foil_z_mm=[Z_FOIL_LO, Z_FOIL_HI], z_range_mm=[VELO['z_lo'], VELO['z_hi']],
                n_bands=len(VELO_BANDS), bands=VELO_BANDS)
