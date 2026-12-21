#!/usr/bin/env python3
"""ALP-ttbar Toy MC v4.0 -- registered runner.

The two-stage discriminator (lambda_pos pre-filter keeping a fraction eps* of the
signal, then the full material tag on the survivors) at loss budgets of 2%, 3% and
3.5%, in a simplified Run 3 LHCb VELO Upgrade I material geometry (velo_geom_v40.py),
compared on the same seeds with the published CMS-like reference geometry.

Only the material geometry changes (band list along the fixed-eta line of flight and
the fiducial z range). Generator, kinematics, resolutions, B field, material scale
f = 0.25, tag formula, overlay, scan, threshold rule and held-out calibration are the
published v3.7 code path (run_v37_prereg.py, imported unchanged).

Geometries  R = published reference (9 generator disks, 17 tag bands, z 200-2500 mm)
            V = VELO (13 bands: RF foil + 12 modules, z 10-180 mm)
Seeds       evaluation i = 250-299 (new), calibration j = i + 50 = 300-349 (new);
            the same seeds are used for R and V (paired comparison).
Budgets     eps* = 0.98, 0.97, 0.965, each with the in-sample and the held-out
            stage-1 threshold; arms T, M, M0; overlay x in {0, 25, 50, 100, 200, 400}.
No pilot: no v4.0 quantity was computed on any registered seed before the freeze.

Gates
  Workers: the pool uses the 'spawn' start method on every platform, so no worker
      inherits module state from the parent. Every task applies its geometry inside the
      worker (apply(REFERENCE) or apply(VELO)), verifies the worker's module state
      exactly before and after the seed, and returns the result tagged with the geometry;
      a mismatch raises, writes v40_geometry_failure.json and stops the run (exit code 2).
  G0  reproduction and identity: the geometry is set with apply(REFERENCE) in the parent
      and in every worker; each module state must equal the state recorded from the
      unchanged modules exactly;
      then, on seeds 150-199 (calibration 200-249), this code path must reproduce the
      published v3.7 per-seed rows (full tag, lambda_pos, in-sample two-stage and
      lost-signal location at eps* = 0.98, 0.97, 0.965; held-out at 0.97, 0.965) --
      relative 1e-9; thresholds (t_full, t_pos, t1, t2s, t1_ho, t2s_ho) exactly equal;
      NaN, missing or finite/non-finite mismatch is a failure. Only published
      quantities are computed on seeds 150-249. If G0 fails, v40_g0_failure.json is
      written and the run stops (exit code 2) before any seed 250-349 is run.
  G1  structure on seeds 250-299 for each geometry: every per-seed result comes from a
      worker whose module state equalled the intended geometry exactly; in-sample eps1 >= eps*;
      in-sample f_fit non-increasing as eps* decreases; window-tracking scan equals the
      published scan; 0 <= ell <= 1; UL_2s <= UL_full / (1 - ell) (relative 1e-9);
      held-out thresholds are lambda_pos values of the calibration seed and equal the
      published rule applied to it; evaluation and calibration seeds are disjoint from
      each other and from seeds 50-249; all quantities finite.
  G2  ceiling: for every geometry, arm, x, eps* and threshold mode, at most 5% of seeds
      with the two-stage optimum at lambda = 100 and background left.

Usage
  python run_v40_prereg.py --closure   # G0 only (reference geometry, seeds 150-249)
  python run_v40_prereg.py --smoke     # code-path test on pre-freeze seeds 0 / 1; pass/fail only
  python run_v40_prereg.py             # registered run

Pre-registration DOI: 10.5281/zenodo.25037192
Predecessor: 10.5281/zenodo.24999100 (v3.7 post-registration)
"""

import os, sys, json, csv, time, hashlib, argparse
import numpy as np
import multiprocessing as mp

_DIR = os.path.dirname(os.path.abspath(__file__))
EXPECTED_MD5 = {
    'run_v37_prereg.py':       '14e4c89c0f2462ee1c916f0f1a5d2f15',
    'v37_prereg_per_seed.csv': '8ea9aca085146275d1033adb7ab83bb9',
}
for fname, expected in EXPECTED_MD5.items():
    actual = hashlib.md5(open(os.path.join(_DIR, fname), 'rb').read()).hexdigest()
    if actual != expected:
        sys.exit(f"FATAL: MD5 mismatch for {fname} ({actual} != {expected}).")

sys.path.insert(0, _DIR)
import run_v37_prereg as R37          # verifies v3.6 and, through it, v3.5-v3.2 and frozen modules
from run_v37_prereg import R35, R36
import velo_geom_v40 as G
REF = G.capture()                     # published geometry, recorded before any change
print("v3.7 module and reference data verified (MD5); reference geometry recorded.")

# ── Pre-registered parameters ──
SEEDS = list(range(250, 300))
CAL_OFFSET = 50
CAL_SEEDS = [i + CAL_OFFSET for i in SEEDS]          # 300-349
CLOSURE_SEEDS = list(R37.SEEDS)                      # 150-199, published v3.7 (calibration 200-249)
EARLIER_SEEDS = list(range(50, 250))                 # every seed used by v3.5-v3.7
X_GRID = list(R37.X_GRID)
ARMS = ('T', 'M', 'M0')
EPS = (0.98, 0.97, 0.965)                            # in-sample and held-out
EPS_V37_IN = (0.98, 0.97, 0.965)                     # published v3.7 in-sample budgets checked in G0
EPS_V37_HO = (0.97, 0.965)                           # published v3.7 held-out budgets checked in G0
GEOMS = (('R', REF), ('V', G.VELO))
T_MAX, CEIL_FRAC, REL_TOL = 100.0, 0.05, 1e-9

C1_LIMIT = 1.01     # rho_V,ho(0.97)
C2_LIMIT = 0.965    # eps1_V,ho(0.97)
C4_LIMIT = 1.005    # rho_V,ho(0.98)
S1_LIMIT = 1.01     # rho_R,ho(0.97)
S2_LIMIT = 0.30     # ffit_R,ho(0.97)
S3_LIMIT = 0.50     # pooled in-band share of lost signal, V, held-out 0.97
S5_LIMIT = 0.002    # |drho_ho_V(0.97)|
D1_LIMIT = 1.01     # rho_V,ho(0.97) at x = 400
D2_LIMIT = 0.005    # |eps1_V,ho - eps*|, every budget

ek = R37.ek


def run_seed(i, eps_in, eps_ho, cal_offset=CAL_OFFSET):
    return R37.run_seed(i, eps_in=eps_in, location=True, eps_ho=eps_ho, cal_offset=cal_offset)


def geom_by_name(name):
    return {'R': REF, 'V': G.VELO}[name]


def set_geometry(geom):
    """Apply a geometry and verify the module state exactly. Returns (ok, state)."""
    st = G.apply(geom)
    ok = st == G.expected_state(geom)
    if geom is REF:
        ok = ok and st == REF['_snapshot']
    return ok, st


class GeometryStateError(RuntimeError):
    pass


def _ensure(name):
    """Apply geometry `name` in THIS process and verify it; raise on any mismatch.
    Called at the start of every task, so a worker never relies on state inherited
    from (or missing from) the parent process."""
    ok, st = set_geometry(geom_by_name(name))
    if not ok:
        raise GeometryStateError(f"worker {os.getpid()}: geometry {name} state mismatch")
    return st


def _task(args):
    """One seed in one geometry, run in a worker: apply + verify geometry, run, verify again."""
    name, i, mode, cal_offset = args
    _ensure(name)
    eps_in, eps_ho = {'closure': (EPS_V37_IN, EPS_V37_HO), 'registered': (EPS, EPS)}[mode]
    o = run_seed(i, eps_in, eps_ho, cal_offset)
    st_after = G.state()
    o['geom'] = name
    o['worker_pid'] = os.getpid()
    o['worker_state_ok'] = (st_after == G.expected_state(geom_by_name(name))
                            and (name != 'R' or st_after == REF['_snapshot']))
    if not o['worker_state_ok']:
        raise GeometryStateError(f"worker {os.getpid()}: geometry {name} changed during seed {i}")
    return o


def _probe(name):
    """Worker-side state after _ensure (used by tests and the smoke test)."""
    return _ensure(name)


def _probe_raw(_):
    """Worker-side state WITHOUT applying anything (used by tests only)."""
    return G.state()


START_METHOD = 'spawn'      # fixed on every platform (macOS default); workers never inherit geometry


def _pool():
    return mp.get_context(START_METHOD).Pool(min(os.cpu_count() or 1, 8))


def run_tasks(name, seeds, mode, cal_offset=CAL_OFFSET):
    """Run seeds in geometry `name` on worker processes. On a worker geometry mismatch the
    details are written to v40_geometry_failure.json and the run stops with exit code 2."""
    try:
        with _pool() as p:
            return p.map(_task, [(name, i, mode, cal_offset) for i in seeds])
    except GeometryStateError as e:
        with open(os.path.join(_DIR, 'v40_geometry_failure.json'), 'w') as f:
            json.dump(dict(geometry=name, mode=mode, error=str(e),
                           note='A worker process did not hold the intended geometry; run stopped.'), f, indent=1)
        print(f"GEOMETRY FAILURE in a worker ({e}); details in v40_geometry_failure.json", flush=True)
        sys.exit(2)


# ── G0 ──
_P = ('ffit', 'ul2s', 'B2s', 'S2s', 'lost_w', 'lostin_w', 'rem_w', 'remin_w', 'ell')
G0_PAIRS = ([k for k in ('ul_full', 'B_full', 'S_full', 'ul_pos', 'B_pos', 'S_pos', 'K_w')] +
            [f'{p}_{ek(e)}' for e in EPS_V37_IN for p in ('eps1',) + _P] +
            [f'{p}_{ek(e)}' for e in EPS_V37_HO for p in ('eps1cal', 'eps1ho') + tuple(q + 'ho' for q in _P)])
G0_T = ['t_full', 't_pos'] + [f't2s_{ek(e)}' for e in EPS_V37_IN] + [f't2sho_{ek(e)}' for e in EPS_V37_HO]
G0_T1 = [f't1_{ek(e)}' for e in EPS_V37_IN] + [f't1ho_{ek(e)}' for e in EPS_V37_HO]
G0_B = [f't1ho_in_cal_{ek(e)}' for e in EPS_V37_HO]


def _tval(s):
    return None if s in ('', 'None', None) else float(s)


def _fval(v):
    if v is None or v == '':
        return float('nan')
    return float(v)


def g0_compare(per_seed, ref_rows):
    bad, mx = [], 0.0
    for o in per_seed:
        for r in o['rows']:
            q = ref_rows.get((o['seed_i'], r['arm'], r['x']))
            if q is None:
                bad.append((o['seed_i'], r['arm'], r['x'], 'missing')); continue
            for k in G0_PAIRS:
                a, b = _fval(r.get(k)), _fval(q.get(k))
                if a == b:
                    continue
                if not (np.isfinite(a) and np.isfinite(b)):
                    bad.append((o['seed_i'], r['arm'], r['x'], k, 'non-finite')); continue
                d = abs(a - b) / max(abs(b), 1e-300)
                mx = max(mx, d)
                if d > REL_TOL:
                    bad.append((o['seed_i'], r['arm'], r['x'], k))
            for k in G0_T:
                if r.get(k) != _tval(q.get(k)):
                    bad.append((o['seed_i'], r['arm'], r['x'], k, 'threshold'))
            for k in G0_T1:
                if not (_fval(r.get(k)) == _fval(q.get(k))):
                    bad.append((o['seed_i'], r['arm'], r['x'], k, 'stage-1 threshold'))
            for k in G0_B:
                if str(bool(r.get(k))) != q.get(k):
                    bad.append((o['seed_i'], r['arm'], r['x'], k, 'flag'))
    return bad, mx


def load_v37():
    ref = {}
    with open(os.path.join(_DIR, 'v37_prereg_per_seed.csv')) as f:
        for r in csv.DictReader(f):
            ref[(int(r['seed_i']), r['arm'], int(r['x']))] = r
    return ref


def _workers_ok(per_seed, name):
    return bool(per_seed) and all(o.get('worker_state_ok') is True and o.get('geom') == name for o in per_seed)


def g0_check(per_seed, identity_ok):
    identity_ok = bool(identity_ok) and _workers_ok(per_seed, 'R')
    bad, mx = g0_compare(per_seed, load_v37())
    seeds_ok = sorted(o['seed_i'] for o in per_seed) == CLOSURE_SEEDS
    cal_ok = sorted(o['cal_seed_j'] for o in per_seed) == [i + CAL_OFFSET for i in CLOSURE_SEEDS]
    n = sum(len(o['rows']) for o in per_seed)
    ok = identity_ok and seeds_ok and cal_ok and not bad and n == len(CLOSURE_SEEDS) * len(ARMS) * len(X_GRID)
    return ok, dict(geometry_identity=identity_ok, n_rows=n, seeds_ok=seeds_ok, cal_seeds_ok=cal_ok,
                    n_mismatches=len(bad), mismatches=bad[:20], max_rel_deviation=mx)


# ── G1, G2 ──
def g1_geom(per_seed, state_ok):
    rows = [r for o in per_seed for r in o['rows']]
    modes = [(e, '') for e in EPS] + [(e, 'ho') for e in EPS]
    eps_ok = all(r[f'eps1_{ek(e)}'] >= e for r in rows for e in EPS)
    ord_ok = all(r[f'ffit_{ek(a)}'] >= r[f'ffit_{ek(b)}'] for r in rows for a, b in zip(EPS[:-1], EPS[1:]))
    scan_devs = [r['scanw_dev'] for r in rows]
    scan_dev = max(scan_devs)
    scan_ok = (all(np.isfinite(v) for v in scan_devs) and scan_dev <= 1e-12
               and all(r['scanw_same_t'] for r in rows))
    ells = [r[f'ell{s}_{ek(e)}'] for r in rows for e, s in modes]
    ell_ok = all(np.isfinite(v) and 0.0 <= v <= 1.0 for v in ells)
    keys = ['ul_full', 'ul_pos'] + [f'{p}{s}_{ek(e)}' for e, s in modes for p in ('ul2s', 'ffit', 't1')] + \
           [f'eps1{s}_{ek(e)}' if s == '' else f'eps1ho_{ek(e)}' for e, s in modes]
    finite_ok = all(np.isfinite(float(r[k])) for r in rows for k in keys)
    bound_dev, bound_finite = 0.0, True
    for r in rows:
        for e, s in modes:
            ell = r[f'ell{s}_{ek(e)}']
            if ell < 1.0:
                bound = r['ul_full'] / (1.0 - ell)
                dv = (r[f'ul2s{s}_{ek(e)}'] - bound) / bound
                if not np.isfinite(dv):
                    bound_finite = False
                else:
                    bound_dev = max(bound_dev, dv)
    bound_ok = bound_finite and bound_dev <= REL_TOL
    cal_ok = all(r[f't1ho_in_cal_{ek(e)}'] for r in rows for e in EPS)
    seeds_ok = sorted(o['seed_i'] for o in per_seed) == SEEDS
    cal_seeds = sorted(o['cal_seed_j'] for o in per_seed)
    disjoint_ok = (cal_seeds == CAL_SEEDS and not (set(cal_seeds) & set(SEEDS))
                   and not (set(SEEDS + cal_seeds) & set(EARLIER_SEEDS)))
    n_ok = len(rows) == len(SEEDS) * len(ARMS) * len(X_GRID)
    ok = all((state_ok, eps_ok, ord_ok, scan_ok, ell_ok, finite_ok, bound_ok, cal_ok, seeds_ok, disjoint_ok, n_ok))
    return ok, dict(geometry_state_exact=state_ok, eps1_meets_target=eps_ok, ffit_ordered=ord_ok,
                    scanw_max_rel_dev=scan_dev, scanw_ok=scan_ok, ell_in_range=ell_ok, finite=finite_ok,
                    max_bound_excess=bound_dev, bound_ok=bound_ok, heldout_threshold_from_calibration=cal_ok,
                    seeds_ok=seeds_ok, seeds_disjoint=disjoint_ok, n_rows_ok=n_ok)


def g1_check(res):
    d = {g: g1_geom(res[g]['per_seed'], res[g]['state_ok'] and _workers_ok(res[g]['per_seed'], g)) for g in res}
    return all(v[0] for v in d.values()), {g: v[1] for g, v in d.items()}


def g2_check(res):
    fr = {}
    for g in res:
        per_seed = res[g]['per_seed']
        n = len(per_seed)
        for arm in ARMS:
            for x in X_GRID:
                rs = [r for o in per_seed for r in o['rows'] if r['arm'] == arm and r['x'] == x]
                for e in EPS:
                    for s in ('', 'ho'):
                        k = ek(e)
                        bad = sum(1 for r in rs if r[f't2s{s}_{k}'] == T_MAX and r[f'B2s{s}_{k}'] > 0)
                        fr[f'{g},{arm},{x},2s{s}_{k}'] = bad / n
    worst = max(fr.values())
    return worst <= CEIL_FRAC, dict(worst_fraction=worst, limit=CEIL_FRAC, t_max=T_MAX, fractions=fr)


# ── Aggregation, predictions, verdict ──
def _ms(v):
    v = np.asarray(v, float)
    if len(v) == 0 or not np.all(np.isfinite(v)):
        return float('nan'), float('nan')
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float('nan')


def aggregate(res):
    agg = {}
    for g in res:
        per_seed = res[g]['per_seed']
        for arm in ARMS:
            for x in X_GRID:
                rs = [r for o in per_seed for r in o['rows'] if r['arm'] == arm and r['x'] == x]
                a = {}
                for e in EPS:
                    for s in ('', 'ho'):
                        k = ek(e)
                        e1 = f'eps1{s}_{k}' if s == '' else f'eps1ho_{k}'
                        for name, vals in ((f'ffit{s}_{k}', [r[f'ffit{s}_{k}'] for r in rs]),
                                           (f'rho{s}_{k}', [r[f'ul2s{s}_{k}'] / r['ul_full'] for r in rs]),
                                           (f'ell{s}_{k}', [r[f'ell{s}_{k}'] for r in rs]),
                                           (f't1{s}_{k}', [r[f't1{s}_{k}'] for r in rs]),
                                           (e1, [r[e1] for r in rs])):
                            a[name], a[name + '_sd'] = _ms(vals)
                        lw = sum(r[f'lost_w{s}_{k}'] for r in rs)
                        rw = sum(r[f'rem_w{s}_{k}'] for r in rs)
                        a[f'inband_lost{s}_{k}'] = sum(r[f'lostin_w{s}_{k}'] for r in rs) / lw if lw > 0 else float('nan')
                        a[f'inband_removed{s}_{k}'] = sum(r[f'remin_w{s}_{k}'] for r in rs) / rw if rw > 0 else float('nan')
                    a[f'drho_ho_{ek(e)}'], a[f'drho_ho_{ek(e)}_sd'] = _ms(
                        [(r[f'ul2sho_{ek(e)}'] - r[f'ul2s_{ek(e)}']) / r['ul_full'] for r in rs])
                a['R_UL'], a['R_UL_sd'] = _ms([r['ul_pos'] / r['ul_full'] for r in rs])
                agg[f'geom={g},arm={arm},x={x}'] = a
    return agg


def _r(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 10)


# id, tier, description, criterion, source(s), comparison, limit
PRED_SPEC = [
    ('C1', 'Core', 'In the VELO geometry the 3% budget with a held-out threshold costs under 1% (M, x = 0)',
     'mean rho_V,ho(0.97) < 1.01', [('V', 'M', 0, 'rhoho_0.970')], '<', C1_LIMIT),
    ('C2', 'Core', 'In the VELO geometry the mean achieved signal retention at the 3% budget, held-out threshold, is at least 96.5% (M, x = 0)',
     'mean eps1_V,ho(0.97) >= 0.965', [('V', 'M', 0, 'eps1ho_0.970')], '>=', C2_LIMIT),
    ('C3', 'Core', 'At the 3% budget, held-out threshold, the VELO geometry sends a larger fraction to the full fit than the reference geometry (M, x = 0, same seeds)',
     'mean f_fit_V,ho(0.97) > mean f_fit_R,ho(0.97)', [('V', 'M', 0, 'ffitho_0.970'), ('R', 'M', 0, 'ffitho_0.970')], 'A>B', None),
    ('C4', 'Core', 'In the VELO geometry the 2% budget with a held-out threshold costs under 0.5% (M, x = 0)',
     'mean rho_V,ho(0.98) < 1.005', [('V', 'M', 0, 'rhoho_0.980')], '<', C4_LIMIT),
    ('S1', 'Secondary', 'The reference geometry reproduces the v3.7 3% result on the new seeds: held-out cost under 1% (M, x = 0)',
     'mean rho_R,ho(0.97) < 1.01', [('R', 'M', 0, 'rhoho_0.970')], '<', S1_LIMIT),
    ('S2', 'Secondary', 'The reference geometry sends under 30% to the full fit at the 3% budget, held-out threshold (M, x = 0)',
     'mean f_fit_R,ho(0.97) < 0.30', [('R', 'M', 0, 'ffitho_0.970')], '<', S2_LIMIT),
    ('S3', 'Secondary', 'In the VELO geometry most lost signal lies inside a material band at the 3% budget, held-out threshold (M, x = 0)',
     'pooled in-band share of lost signal, V, ho, eps* = 0.97, > 0.5', [('V', 'M', 0, 'inband_lostho_0.970')], '>', S3_LIMIT),
    ('S4', 'Secondary', 'In the VELO geometry the cost rises from the 3% to the 3.5% budget, in-sample threshold (M, x = 0)',
     'mean rho_V(0.965) > mean rho_V(0.97)', [('V', 'M', 0, 'rho_0.965'), ('V', 'M', 0, 'rho_0.970')], 'A>B', None),
    ('S5', 'Secondary', 'In the VELO geometry held-out and in-sample costs agree at the 3% budget (M, x = 0)',
     '|mean (UL_2s,ho - UL_2s) / UL_full, V, eps* = 0.97| < 0.002', [('V', 'M', 0, 'drho_ho_0.970')], 'abs<', S5_LIMIT),
    ('S6', 'Secondary', 'The position term alone is further from the full tag in the VELO geometry than in the reference geometry (M, x = 0)',
     'mean (UL_pos / UL_full)_V > mean (UL_pos / UL_full)_R', [('V', 'M', 0, 'R_UL'), ('R', 'M', 0, 'R_UL')], 'A>B', None),
    ('D1', 'Diagnostic', 'In the VELO geometry the 3% held-out cost stays under 1% at the largest overlay (M, x = 400)',
     'mean rho_V,ho(0.97, x = 400) < 1.01', [('V', 'M', 400, 'rhoho_0.970')], '<', D1_LIMIT),
    ('D2', 'Diagnostic', 'In the VELO geometry the mean achieved signal retention deviates from every held-out target by less than 0.5 pp (M, x = 0)',
     'max over eps* of |mean eps1_V,ho - eps*| < 0.005', [('V', 'M', 0, f'eps1ho_{ek(e)}') for e in EPS], 'calib', D2_LIMIT),
]


def evaluate_predictions(agg, gates_ok, g2_ok):
    out = []
    for pid, tier, desc, crit, src, cmp, lim in PRED_SPEC:
        p = dict(id=pid, tier=tier, description=desc, criterion=crit)
        if not gates_ok:
            p.update(value=None, status='NOT EVALUATED'); out.append(p); continue
        if not g2_ok:
            p.update(value=None, status='NOT EVALUABLE'); out.append(p); continue
        v = [_r(agg.get(f'geom={g},arm={a},x={x}', {}).get(k, float('nan'))) for g, a, x, k in src]
        if any(t is None for t in v):
            p.update(value=None, status='NOT EVALUABLE'); out.append(p); continue
        if cmp == 'A>B':
            ok = v[0] > v[1]; val = v
        elif cmp == 'calib':
            dev = max(abs(a - e) for a, e in zip(v, EPS)); ok = dev < lim; val = round(dev, 10)
        else:
            val = v[0]
            ok = {'<': val < lim, '>': val > lim, '>=': val >= lim, 'abs<': abs(val) < lim}[cmp]
        p.update(value=val, status='CONFIRMED' if ok else 'REFUTED')
        out.append(p)
    return out


def overall_verdict(gates, preds):
    if not (gates['g0_passed'] and gates['g1_passed']):
        return 'NOT EVALUATED (code failure)'
    if not gates['g2_passed']:
        return 'INDETERMINATE (ceiling)'
    st = {p['id']: p['status'] for p in preds}
    core = [st[c] for c in ('C1', 'C2', 'C3', 'C4')]
    if any(s not in ('CONFIRMED', 'REFUTED') for s in core):
        return 'INDETERMINATE'
    if all(s == 'CONFIRMED' for s in core):
        return 'SUPPORTED'
    if st['C1'] == 'REFUTED' and st['C4'] == 'REFUTED':
        return 'NOT SUPPORTED'
    return 'PARTIAL'


# ── Output ──
_clean = R37._clean
_PP = ('ffit', 'ul2s', 't2s', 'B2s', 'S2s', 'lost_w', 'lostin_w', 'rem_w', 'remin_w', 'ell')
ROW_KEYS = (['geom', 'seed_i', 'cal_seed_j', 'arm', 'x', 'ul_full', 't_full', 'B_full', 'S_full', 'ul_pos', 't_pos',
             'B_pos', 'S_pos', 'scanw_dev', 'scanw_same_t', 'K_w'] +
            [f'{p}_{ek(e)}' for e in EPS for p in ('t1', 'eps1') + _PP] +
            [f'{p}_{ek(e)}' for e in EPS for p in ('t1ho', 'eps1cal', 't1ho_in_cal', 'eps1ho') +
             tuple(q + 'ho' for q in _PP)])


def write_outputs(res, agg, preds, verdict, gates, runtime_s):
    with open(os.path.join(_DIR, 'v40_prereg_per_seed.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(ROW_KEYS)
        for g in res:
            for o in res[g]['per_seed']:
                for r in o['rows']:
                    r = dict(r, geom=g)
                    wr.writerow(['' if r.get(k) is None else r.get(k) for k in ROW_KEYS])
    with open(os.path.join(_DIR, 'v40_prereg_prediction_scorecard.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['ID', 'Tier', 'Description', 'Criterion', 'Value', 'Status'])
        for gid, key, desc in (('G0', 'g0_passed', 'Geometry identity and reproduction of the published v3.7 per-seed rows (seeds 150-199)'),
                               ('G1', 'g1_passed', 'Structural checks per geometry (seeds 250-299, calibration 300-349)'),
                               ('G2', 'g2_passed', 'Ceiling criterion for the two-stage optima')):
            wr.writerow([gid, 'Gate', desc, '', '', 'PASS' if gates[key] else 'FAIL'])
        for p in preds:
            wr.writerow([p['id'], p['tier'], p['description'], p['criterion'], p['value'], p['status']])
        wr.writerow(['OVERALL', '', 'Overall verdict', '', '', verdict])
    out = dict(config=dict(seeds=[SEEDS[0], SEEDS[-1]], calibration_seeds=[CAL_SEEDS[0], CAL_SEEDS[-1]],
                           closure_seeds=[CLOSURE_SEEDS[0], CLOSURE_SEEDS[-1]], x_grid=X_GRID, arms=list(ARMS),
                           eps=list(EPS), t_max=T_MAX, ceil_frac=CEIL_FRAC,
                           geometry_reference=dict((k, v) for k, v in REF.items() if k != '_snapshot'),
                           geometry_velo=G.summary(),
                           prereg_doi='10.5281/zenodo.25037192', predecessor_doi='10.5281/zenodo.24999100'),
               gates=gates, aggregate=agg, predictions=preds, overall_verdict=verdict,
               per_seed={g: res[g]['per_seed'] for g in res}, runtime_s=runtime_s)
    with open(os.path.join(_DIR, 'v40_prereg_results.json'), 'w') as f:
        json.dump(_clean(out), f, indent=1)


def _run_g0():
    id_ok, _ = set_geometry(REF)
    clo = run_tasks('R', CLOSURE_SEEDS, 'closure')
    return g0_check(clo, id_ok)


def spawn_check():
    """Worker-side geometry under the registered start method. The parent first applies VELO;
    a worker that applies nothing must still hold the reference geometry (nothing is
    inherited), and a worker that runs _ensure(name) must hold exactly geometry `name`."""
    set_geometry(G.VELO)
    with _pool() as p:
        raw = p.map(_probe_raw, [0, 1])
        pv = p.map(_probe, ['V', 'V'])
        pr = p.map(_probe, ['R', 'R'])
    set_geometry(REF)
    return dict(start_method=START_METHOD,
                raw_worker_not_inherited=all(s == REF['_snapshot'] for s in raw),
                worker_V_exact=all(s == G.expected_state(G.VELO) for s in pv),
                worker_R_exact=all(s == REF['_snapshot'] for s in pr))


def closure():
    t0 = time.time()
    ok, d = _run_g0()
    out = dict(g0_passed=ok, g0=d, runtime_s=round(time.time() - t0, 1),
               note=('Closure mode: reference geometry set through apply(REFERENCE); seeds 150-199 with '
                     'calibration seeds 200-249; published v3.7 quantities only. No VELO-geometry quantity '
                     'was computed and no seed 250-349 was touched.'))
    with open(os.path.join(_DIR, 'v40_prefreeze_closure.json'), 'w') as f:
        json.dump(_clean(out), f, indent=1)
    print(f"G0 ({d['n_rows']} rows, geometry identity {d['geometry_identity']}): {'PASS' if ok else 'FAIL'}; "
          f"mismatches {d['n_mismatches']}; max rel dev {d['max_rel_deviation']:.1e}; {out['runtime_s']} s", flush=True)
    if not ok:
        with open(os.path.join(_DIR, 'v40_g0_failure.json'), 'w') as f:
            json.dump(_clean(dict(out, mode='closure')), f, indent=1)
        sys.exit(2)


def smoke():
    """Code-path test on pre-freeze seed 0 with calibration seed 1 (not registered), both
    geometries. Pass/fail only; no metric is printed or written."""
    t0 = time.time()
    need = set(ROW_KEYS) - {'geom', 'seed_i', 'cal_seed_j'}
    sc = spawn_check()
    ok = all(v for k, v in sc.items() if k != 'start_method')
    for g, _ in GEOMS:
        o = run_tasks(g, [0], 'registered', cal_offset=1)[0]          # same worker path as the registered run
        rows = o['rows']
        ok = ok and o['worker_state_ok'] and o['geom'] == g and (
            len(rows) == len(ARMS) * len(X_GRID) and all(need <= set(r) for r in rows)
            and all(np.isfinite(r['ul_full']) for r in rows)
            and all(r[f't1ho_in_cal_{ek(e)}'] for r in rows for e in EPS))
    ok = ok and set_geometry(REF)[0]
    print(f"Smoke test (start method {START_METHOD}; worker geometry checks; seed i=0, calibration seed 1, "
          f"geometries R and V through the registered worker path, {len(ARMS)} arms x {len(X_GRID)} x, "
          f"{time.time() - t0:.0f} s): {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


def abort_on_g0(d0, runtime_s):
    out = dict(g0_passed=False, g0=d0, runtime_s=runtime_s, overall_verdict='NOT EVALUATED (code failure)',
               note='G0 failed; the registered run was stopped before any seed 250-349 was run.')
    with open(os.path.join(_DIR, 'v40_g0_failure.json'), 'w') as f:
        json.dump(_clean(out), f, indent=1)
    print(f"G0 FAILED ({d0['n_mismatches']} mismatches, identity={d0['geometry_identity']}); details in "
          f"v40_g0_failure.json. Seeds 250-349 not run. Overall verdict: NOT EVALUATED (code failure)", flush=True)
    sys.exit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--closure', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.smoke:
        return smoke()
    if a.closure:
        return closure()
    t0 = time.time()
    ok0, d0 = _run_g0()
    print(f"G0: {'PASS' if ok0 else 'FAIL'}", flush=True)
    if not ok0:
        abort_on_g0(d0, round(time.time() - t0, 1))
    res = {}
    for g, geom in GEOMS:
        st_ok, _ = set_geometry(geom)                                 # parent (for the record)
        per_seed = run_tasks(g, SEEDS, 'registered')                  # each worker applies and verifies g
        res[g] = dict(per_seed=per_seed, state_ok=st_ok)
        print(f"Geometry {g}: {len(per_seed)} seeds done ({time.time() - t0:.0f} s)", flush=True)
    set_geometry(REF)
    ok1, d1 = g1_check(res)
    ok2, d2 = g2_check(res)
    gates = dict(g0_passed=ok0, g0=d0, g1_passed=ok1, g1=d1, g2_passed=ok2, g2=d2)
    agg = aggregate(res) if (ok0 and ok1) else {}
    preds = evaluate_predictions(agg, ok0 and ok1, ok2)
    verdict = overall_verdict(gates, preds)
    write_outputs(res, agg, preds, verdict, gates, round(time.time() - t0, 1))
    print(f"G0: {'PASS' if ok0 else 'FAIL'}   G1: {'PASS' if ok1 else 'FAIL'}   "
          f"G2: {'PASS' if ok2 else 'FAIL'} (worst fraction {d2['worst_fraction']:.2f})")
    print(f"Done in {time.time() - t0:.1f} s. Overall verdict: {verdict}")


if __name__ == '__main__':
    main()
