#!/usr/bin/env python3
"""ALP-ttbar Toy MC v4.0b -- registered runner (FCC-ee-motivated material-budget scan).

A short detour from the v4.x line. The v4.0 simplified Run 3 LHCb VELO geometry
(13 bands: RF foil + 12 modules, z = 10-180 mm) and the 17 MeV ALP are kept. The
material budget of every band is multiplied by a scale s in {1, 0.5, 0.25, 0.1}:
  arm A  -- conversion probability only (band X/X0 x s); the multiple-scattering
            term of the resolution model is unchanged;
  arm B  -- conversion probability and multiple scattering (MS_TERM x sqrt(s));
            s = 1 is identical to arm A and is not run twice.
Everything else is the published v4.0 code path (run_v40_prereg.py and, through it,
run_v37_prereg.py and the frozen modules, imported unchanged).

Configurations   A1, A0.5, A0.25, A0.1, B0.5, B0.25, B0.1
Seeds            evaluation i = 350-399, calibration j = i + 50 = 400-449 (new)
Budgets          eps* = 0.98, 0.97, 0.965, in-sample and held-out
Counts reported  per seed: base conversion candidates (MC count and weighted yield),
                 candidates sent to the full fit (f_fit x count), and f_fit.

Workers: start method spawn on every platform; every task sets geometry, scale and
multiple-scattering term inside the worker and verifies the worker's module state
exactly before and after the seed; a mismatch stops the run (exit code 2).

Gates
  G0  reproduction: configuration A1 run through this code path on the v4.0 evaluation
      seeds 250-299 (calibration 300-349) reproduces every published v4.0 VELO row
      (geometry V) -- values relative 1e-9, thresholds and flags exactly, NaN/missing
      fails; worker state equal to the v4.0 VELO state with the unchanged MS term.
      On failure v40b_g0_failure.json is written and the run stops (exit code 2).
  G1  structure per configuration on seeds 350-399 (as v4.0 G1, plus: worker scale and
      MS term exact; count of base conversions > 0; n_fit = f_fit x n_base integer).
  G2  ceiling: <= 5% of seeds with the two-stage optimum at lambda = 100 and B > 0,
      for every configuration, arm, x, eps* and threshold mode.

Usage
  python run_v40b_prereg.py --closure   # G0 only
  python run_v40b_prereg.py --smoke     # code-path test on pre-freeze seeds 0/1; pass/fail only
  python run_v40b_prereg.py             # registered run

Pre-registration DOI: 10.5281/zenodo.25147235
Predecessor: 10.5281/zenodo.25116853 (v4.0 post-registration)
"""
import os, sys, json, csv, time, hashlib, argparse, math
import numpy as np
import multiprocessing as mp

_DIR = os.path.dirname(os.path.abspath(__file__))
EXPECTED_MD5 = {
    'run_v40_prereg.py':       'ce0ad3efd67139daa8af785354ce93dd',
    'velo_geom_v40.py':        '7648416a837f1e8488e5878c30840160',
    'v40_prereg_per_seed.csv': 'f83809a9e18ec1402ba38771b3cbf2e8',
}
for fname, expected in EXPECTED_MD5.items():
    actual = hashlib.md5(open(os.path.join(_DIR, fname), 'rb').read()).hexdigest()
    if actual != expected:
        sys.exit(f"FATAL: MD5 mismatch for {fname} ({actual} != {expected}).")

sys.path.insert(0, _DIR)
import run_v40_prereg as R40           # verifies v3.7 and, through it, v3.6-v3.2 and frozen modules
from run_v40_prereg import R37, G
from run_v37_prereg import R35, R36
from run_v36_prereg import R33
import endcap_sim
MS0 = float(endcap_sim.MS_TERM)        # published multiple-scattering term (f = 0.25)
print("v4.0 module and reference data verified (MD5).")

# ── Pre-registered parameters ──
SEEDS = list(range(350, 400))
CAL_OFFSET = 50
CAL_SEEDS = [i + CAL_OFFSET for i in SEEDS]           # 400-449
CLOSURE_SEEDS = list(R40.SEEDS)                       # 250-299 (v4.0)
EARLIER_SEEDS = list(range(50, 350))
X_GRID = list(R40.X_GRID)
ARMS = ('T', 'M', 'M0')
EPS = R40.EPS                                          # (0.98, 0.97, 0.965)
SCALES = (1.0, 0.5, 0.25, 0.1)
CONFIGS = [('A', s) for s in SCALES] + [('B', s) for s in SCALES[1:]]
T_MAX, CEIL_FRAC, REL_TOL = 100.0, 0.05, 1e-9
ek = R37.ek

C1_LIMIT = 0.02     # |f_fit^A(0.1) - f_fit^A(1)|
C2_LIMIT = 1.01     # rho_ho(0.97), every configuration
C4_LIMIT = 0.02     # |f_fit^B(s) - f_fit^A(s)|, s = 0.5, 0.25, 0.1
S2_LIMIT = 0.965    # eps1_ho(0.97), every configuration
S3_REF, S3_LIMIT = 0.8293887583, 0.02   # v4.0 f_fit_V,ho(0.97) and replication margin
S4_LIMIT = 0.002    # |rho^B_ho - rho^A_ho|, s = 0.5, 0.25, 0.1
S5_LO, S5_HI = 0.09, 0.11   # weighted conversion-yield ratio A0.1 / A1
D2_LIMIT = 0.005


def cname(arm, s):
    return f"{arm}{s:g}"


def geom_for(s):
    bands = [(z, x0 * s, hw) for z, x0, hw in G.VELO_BANDS]
    return dict(name=f'VELO_x{s:g}', gen=bands, tag=bands, z_lo=G.VELO['z_lo'], z_hi=G.VELO['z_hi'])


def ms_for(arm, s):
    return MS0 * math.sqrt(s) if arm == 'B' else MS0


class StateError(RuntimeError):
    pass


def set_config(arm, s):
    """Apply geometry (scale s) and MS term in THIS process; verify exactly."""
    geom = geom_for(s)
    st = G.apply(geom)
    endcap_sim.MS_TERM = ms_for(arm, s)
    ok = (st == G.expected_state(geom) and endcap_sim.MS_TERM == ms_for(arm, s))
    if arm == 'A' and s == 1.0:
        ok = ok and st == G.expected_state(G.VELO)
    return ok


def restore():
    endcap_sim.MS_TERM = MS0
    return R40.set_geometry(R40.REF)[0] and endcap_sim.MS_TERM == MS0


def run_seed(i, cal_offset=CAL_OFFSET):
    """R37.run_seed (published) with per-seed counts of conversion candidates."""
    t0 = time.time()
    ctx = R33.make_context(i)
    ctx_cal = R33.make_context(i + cal_offset)
    rows = [R37.eval_row(arm, ctx, x, EPS, True, ctx_cal, EPS) for arm in ARMS for x in X_GRID]
    base = ctx['conv']['base']
    n_base = int(base.sum())
    w_base = float(ctx['conv']['w'][base].sum())
    for r in rows:
        r['seed_i'] = i
        r['cal_seed_j'] = i + cal_offset
        r['n_conv_base'] = n_base
        r['w_conv_base'] = w_base
        for e in EPS:
            for suf in ('', 'ho'):
                k = f'{suf}_{ek(e)}'
                r[f'n_fit{k}'] = int(round(r[f'ffit{k}'] * n_base))
    return dict(seed_i=i, cal_seed_j=i + cal_offset, rows=rows, n_conv_base=n_base, w_conv_base=w_base,
                time_s=round(time.time() - t0, 1))


def _task(args):
    arm, s, i, cal_offset = args
    if not set_config(arm, s):
        raise StateError(f"worker {os.getpid()}: configuration {cname(arm, s)} state mismatch")
    o = run_seed(i, cal_offset)
    ok_after = (G.state() == G.expected_state(geom_for(s)) and endcap_sim.MS_TERM == ms_for(arm, s))
    if not ok_after:
        raise StateError(f"worker {os.getpid()}: configuration {cname(arm, s)} changed during seed {i}")
    o.update(config=cname(arm, s), arm_cfg=arm, scale=s, ms_term=endcap_sim.MS_TERM, worker_state_ok=True)
    return o


def _probe(args):
    arm, s = args
    ok = set_config(arm, s)
    return dict(ok=ok, state=G.state(), ms=endcap_sim.MS_TERM)


START_METHOD = 'spawn'


def _pool():
    return mp.get_context(START_METHOD).Pool(min(os.cpu_count() or 1, 8))


def run_tasks(arm, s, seeds, cal_offset=CAL_OFFSET):
    try:
        with _pool() as p:
            return p.map(_task, [(arm, s, i, cal_offset) for i in seeds])
    except StateError as e:
        with open(os.path.join(_DIR, 'v40b_state_failure.json'), 'w') as f:
            json.dump(dict(config=cname(arm, s), error=str(e)), f, indent=1)
        print(f"STATE FAILURE ({e}); run stopped.", flush=True)
        sys.exit(2)


# ── G0 ──
V40_KEYS = [k for k in R40.ROW_KEYS if k not in ('geom', 'seed_i', 'cal_seed_j', 'arm', 'x')]
THR = [k for k in V40_KEYS if k in ('t_full', 't_pos') or k.startswith('t1') and not k.startswith('t1ho_in_cal')
       or k.startswith('t2s')]
FLAGS = [k for k in V40_KEYS if k == 'scanw_same_t' or k.startswith('t1ho_in_cal')]
VALS = [k for k in V40_KEYS if k not in THR and k not in FLAGS]


def _f(v):
    if v is None or v == '':
        return float('nan')
    return float(v)


def _t(v):
    return None if v in ('', 'None', None) else float(v)


def load_v40V():
    ref = {}
    with open(os.path.join(_DIR, 'v40_prereg_per_seed.csv')) as f:
        for r in csv.DictReader(f):
            if r['geom'] == 'V':
                ref[(int(r['seed_i']), r['arm'], int(r['x']))] = r
    return ref


def g0_compare(per_seed, ref):
    bad, mx = [], 0.0
    for o in per_seed:
        for r in o['rows']:
            q = ref.get((o['seed_i'], r['arm'], r['x']))
            if q is None:
                bad.append((o['seed_i'], r['arm'], r['x'], 'missing')); continue
            for k in VALS:
                a, b = _f(r.get(k)), _f(q.get(k))
                if a == b:
                    continue
                if not (np.isfinite(a) and np.isfinite(b)):
                    bad.append((o['seed_i'], r['arm'], r['x'], k, 'non-finite')); continue
                d = abs(a - b) / max(abs(b), 1e-300)
                mx = max(mx, d)
                if d > REL_TOL:
                    bad.append((o['seed_i'], r['arm'], r['x'], k))
            for k in THR:
                a = r.get(k)
                a = None if a is None else float(a)
                b = _t(q.get(k))
                if not ((a is None and b is None) or (a is not None and b is not None and a == b)):
                    bad.append((o['seed_i'], r['arm'], r['x'], k, 'threshold'))
            for k in FLAGS:
                if str(bool(r.get(k))) != q.get(k):
                    bad.append((o['seed_i'], r['arm'], r['x'], k, 'flag'))
    return bad, mx


def rows_exact(per_seed, seeds, cal_offset=CAL_OFFSET):
    """Every (seed, arm, x) appears exactly once, the seeds are exactly `seeds`, and every
    per-seed record and every row carries seed_i = i and cal_seed_j = i + cal_offset."""
    keys = [(r.get('seed_i'), r.get('arm'), r.get('x')) for o in per_seed for r in o['rows']]
    want = {(i, a, x) for i in seeds for a in ARMS for x in X_GRID}
    unique_ok = len(keys) == len(set(keys)) and set(keys) == want
    seeds_ok = sorted(o['seed_i'] for o in per_seed) == list(seeds)
    cal_ok = all(o.get('cal_seed_j') == o['seed_i'] + cal_offset
                 and all(r.get('seed_i') == o['seed_i'] and r.get('cal_seed_j') == o['seed_i'] + cal_offset
                         for r in o['rows']) for o in per_seed)
    return unique_ok and seeds_ok and cal_ok, dict(rows_unique_and_complete=unique_ok, seeds_exact=seeds_ok,
                                                    cal_seeds_j_eq_i_plus_offset=cal_ok)


def g0_check(per_seed):
    bad, mx = g0_compare(per_seed, load_v40V())
    seeds_ok, rd = rows_exact(per_seed, CLOSURE_SEEDS)
    state_ok = all(o.get('worker_state_ok') is True and o.get('config') == 'A1' and o.get('ms_term') == MS0
                   for o in per_seed)
    n = sum(len(o['rows']) for o in per_seed)
    ok = seeds_ok and state_ok and not bad and n == len(CLOSURE_SEEDS) * len(ARMS) * len(X_GRID)
    return ok, dict(n_rows=n, seeds_ok=seeds_ok, row_checks=rd, worker_state_ok=state_ok, n_mismatches=len(bad),
                    mismatches=bad[:20], max_rel_deviation=mx)


# ── G1, G2 ──
def g1_cfg(per_seed, cfg):
    rows = [r for o in per_seed for r in o['rows']]
    modes = [(e, '') for e in EPS] + [(e, 'ho') for e in EPS]
    eps_ok = all(r[f'eps1_{ek(e)}'] >= e for r in rows for e in EPS)
    ord_ok = all(r[f'ffit_{ek(a)}'] >= r[f'ffit_{ek(b)}'] for r in rows for a, b in zip(EPS[:-1], EPS[1:]))
    scan_ok = all(np.isfinite(r['scanw_dev']) and r['scanw_dev'] <= 1e-12 and r['scanw_same_t'] for r in rows)
    ell_ok = all(np.isfinite(r[f'ell{s}_{ek(e)}']) and 0.0 <= r[f'ell{s}_{ek(e)}'] <= 1.0 for r in rows for e, s in modes)
    keys = ['ul_full', 'ul_pos'] + [f'{p}{s}_{ek(e)}' for e, s in modes for p in ('ul2s', 'ffit', 't1')]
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
    count_ok = all(o['n_conv_base'] > 0 for o in per_seed) and all(
        abs(r[f'n_fit{s}_{ek(e)}'] - r[f'ffit{s}_{ek(e)}'] * r['n_conv_base']) < 1e-6 for r in rows for e, s in modes)
    arm, s = cfg
    state_ok = all(o.get('worker_state_ok') is True and o.get('config') == cname(arm, s)
                   and o.get('ms_term') == ms_for(arm, s) for o in per_seed)
    seeds_ok = rows_exact(per_seed, SEEDS)[0]
    cal_seeds = sorted(o['cal_seed_j'] for o in per_seed)
    disjoint_ok = (cal_seeds == CAL_SEEDS and not (set(SEEDS + cal_seeds) & set(EARLIER_SEEDS))
                   and not (set(SEEDS) & set(cal_seeds)))
    n_ok = len(rows) == len(SEEDS) * len(ARMS) * len(X_GRID)
    ok = all((eps_ok, ord_ok, scan_ok, ell_ok, finite_ok, bound_ok, cal_ok, count_ok, state_ok, seeds_ok,
              disjoint_ok, n_ok))
    return ok, dict(eps1_meets_target=eps_ok, ffit_ordered=ord_ok, scanw_ok=scan_ok, ell_in_range=ell_ok,
                    finite=finite_ok, max_bound_excess=bound_dev, bound_ok=bound_ok,
                    heldout_threshold_from_calibration=cal_ok, counts_ok=count_ok, worker_state_exact=state_ok,
                    seeds_ok=seeds_ok, seeds_disjoint=disjoint_ok, n_rows_ok=n_ok)


def g1_check(res):
    d = {c: g1_cfg(res[c], cfg) for c, cfg in ((cname(*cf), cf) for cf in CONFIGS)}
    return all(v[0] for v in d.values()), {c: v[1] for c, v in d.items()}


def g2_check(res):
    fr = {}
    for c in res:
        n = len(res[c])
        for arm in ARMS:
            for x in X_GRID:
                rs = [r for o in res[c] for r in o['rows'] if r['arm'] == arm and r['x'] == x]
                for e in EPS:
                    for s in ('', 'ho'):
                        k = ek(e)
                        fr[f'{c},{arm},{x},2s{s}_{k}'] = sum(
                            1 for r in rs if r[f't2s{s}_{k}'] == T_MAX and r[f'B2s{s}_{k}'] > 0) / n
    worst = max(fr.values())
    return worst <= CEIL_FRAC, dict(worst_fraction=worst, limit=CEIL_FRAC, fractions=fr)


# ── aggregation, predictions, verdict ──
def _ms(v):
    v = np.asarray(v, float)
    if len(v) == 0 or not np.all(np.isfinite(v)):
        return float('nan'), float('nan')
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else float('nan'))


def aggregate(res):
    agg = {}
    for c in res:
        per_seed = res[c]
        a0 = {}
        a0['n_conv_base'], a0['n_conv_base_sd'] = _ms([o['n_conv_base'] for o in per_seed])
        a0['w_conv_base'], a0['w_conv_base_sd'] = _ms([o['w_conv_base'] for o in per_seed])
        for arm in ARMS:
            for x in X_GRID:
                rs = [r for o in per_seed for r in o['rows'] if r['arm'] == arm and r['x'] == x]
                a = dict(a0)
                for e in EPS:
                    for s in ('', 'ho'):
                        k = ek(e)
                        e1 = f'eps1_{k}' if s == '' else f'eps1ho_{k}'
                        for name, vals in ((f'ffit{s}_{k}', [r[f'ffit{s}_{k}'] for r in rs]),
                                           (f'n_fit{s}_{k}', [r[f'n_fit{s}_{k}'] for r in rs]),
                                           (f'w_fit{s}_{k}', [r[f'ffit{s}_{k}'] * r['w_conv_base'] for r in rs]),
                                           (f'rho{s}_{k}', [r[f'ul2s{s}_{k}'] / r['ul_full'] for r in rs]),
                                           (f'ell{s}_{k}', [r[f'ell{s}_{k}'] for r in rs]),
                                           (e1, [r[e1] for r in rs])):
                            a[name], a[name + '_sd'] = _ms(vals)
                a['R_UL'], a['R_UL_sd'] = _ms([r['ul_pos'] / r['ul_full'] for r in rs])
                a['B_full'], a['B_full_sd'] = _ms([r['B_full'] for r in rs])
                a['S_full'], a['S_full_sd'] = _ms([r['S_full'] for r in rs])
                agg[f'cfg={c},arm={arm},x={x}'] = a
    return agg


def _r(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 10)


def D(v):
    """Derived difference or ratio, rounded exactly like a displayed mean (10 decimals);
    the same rounded number is compared with the margin and written to the scorecard."""
    return round(float(v), 10)


def V(agg, c, k, x=0, arm='M'):
    return _r(agg.get(f'cfg={c},arm={arm},x={x}', {}).get(k, float('nan')))


ALLC = [cname(*cf) for cf in CONFIGS]
BC = [cname('B', s) for s in SCALES[1:]]

PRED_SPEC = [
    ('C1', 'Core', 'Lighter material leaves the fraction sent to the full fit unchanged when only the conversion probability changes',
     '|f_fit^A0.1 - f_fit^A1| < 0.02 (ho, 0.97)'),
    ('C2', 'Core', 'The 3% held-out cost stays under 1% in every configuration',
     'rho_ho(0.97) < 1.01 for A1, A0.5, A0.25, A0.1, B0.5, B0.25, B0.1'),
    ('C3', 'Core', 'Lighter material reduces the selected background of the full tag',
     'mean B_full^A0.1 < mean B_full^A1'),
    ('C4', 'Core', 'Scaling multiple scattering as well has no practical effect on the full-fit fraction',
     '|f_fit^B(s) - f_fit^A(s)| < 0.02 for s = 0.5, 0.25, 0.1 (ho, 0.97)'),
    ('S1', 'Secondary', 'Fewer candidates reach the full fit in absolute terms when material is lighter',
     'mean n_fit^A0.1 < mean n_fit^A0.5 < mean n_fit^A1 (ho, 0.97)'),
    ('S2', 'Secondary', 'Mean achieved signal retention at the 3% budget is at least 96.5% in every configuration',
     'eps1_ho(0.97) >= 0.965 for all seven configurations'),
    ('S3', 'Secondary', 'A1 replicates the v4.0 VELO full-fit fraction on new seeds',
     '|f_fit^A1 - 0.8294| < 0.02 (ho, 0.97)'),
    ('S4', 'Secondary', 'Scaling multiple scattering as well changes the 3% cost by less than 0.2 percentage points',
     '|rho^B_ho(s) - rho^A_ho(s)| < 0.002 for s = 0.5, 0.25, 0.1 (0.97)'),
    ('S5', 'Secondary', 'The weighted conversion yield scales with the material budget (thin-layer limit)',
     '0.09 < mean w_conv^A0.1 / mean w_conv^A1 < 0.11'),
    ('S6', 'Secondary', 'The 2% held-out cost stays under 0.5% at the lightest material',
     'rho^A0.1_ho(0.98) < 1.005'),
    ('D1', 'Diagnostic', 'Lighter material reduces the 3% held-out cost at the largest overlay',
     'rho^A0.1_ho(0.97, x = 400) < rho^A1_ho(0.97, x = 400)'),
    ('D2', 'Diagnostic', 'Mean retention deviates from every held-out target by less than 0.5 pp in every configuration',
     'max over configurations and eps* of |eps1_ho - eps*| < 0.005'),
]


def evaluate_predictions(agg, gates_ok, g2_ok):
    out = []
    for pid, tier, desc, crit in PRED_SPEC:
        p = dict(id=pid, tier=tier, description=desc, criterion=crit)
        if not gates_ok:
            p.update(value=None, status='NOT EVALUATED'); out.append(p); continue
        if not g2_ok:
            p.update(value=None, status='NOT EVALUABLE'); out.append(p); continue
        try:
            if pid == 'C1':
                v = [V(agg, 'A0.1', 'ffitho_0.970'), V(agg, 'A1', 'ffitho_0.970')]; d = D(abs(v[0] - v[1])); ok = d < C1_LIMIT; val = v + [d]
            elif pid == 'C2':
                v = [V(agg, c, 'rhoho_0.970') for c in ALLC]; ok = all(t < C2_LIMIT for t in v); val = v
            elif pid == 'C3':
                v = [V(agg, 'A0.1', 'B_full'), V(agg, 'A1', 'B_full')]; ok = v[0] < v[1]; val = v
            elif pid == 'C4':
                v = [D(abs(V(agg, f'B{s:g}', 'ffitho_0.970') - V(agg, f'A{s:g}', 'ffitho_0.970'))) for s in SCALES[1:]]
                ok = all(t < C4_LIMIT for t in v); val = v
            elif pid == 'S1':
                v = [V(agg, c, 'n_fitho_0.970') for c in ('A0.1', 'A0.5', 'A1')]; ok = v[0] < v[1] < v[2]; val = v
            elif pid == 'S2':
                v = [V(agg, c, 'eps1ho_0.970') for c in ALLC]; ok = all(t >= S2_LIMIT for t in v); val = v
            elif pid == 'S3':
                v = V(agg, 'A1', 'ffitho_0.970'); d = D(abs(v - S3_REF)); ok = d < S3_LIMIT; val = [v, d]
            elif pid == 'S4':
                v = [D(abs(V(agg, f'B{s:g}', 'rhoho_0.970') - V(agg, f'A{s:g}', 'rhoho_0.970'))) for s in SCALES[1:]]
                ok = all(t < S4_LIMIT for t in v); val = v
            elif pid == 'S5':
                v = D(V(agg, 'A0.1', 'w_conv_base') / V(agg, 'A1', 'w_conv_base')); ok = S5_LO < v < S5_HI; val = v
            elif pid == 'S6':
                v = V(agg, 'A0.1', 'rhoho_0.980'); ok = v < 1.005; val = v
            elif pid == 'D1':
                v = [V(agg, 'A0.1', 'rhoho_0.970', x=400), V(agg, 'A1', 'rhoho_0.970', x=400)]; ok = v[0] < v[1]; val = v
            elif pid == 'D2':
                v = max(D(abs(V(agg, c, f'eps1ho_{ek(e)}') - e)) for c in ALLC for e in EPS); ok = v < D2_LIMIT; val = v
            p.update(value=val, status='CONFIRMED' if ok else 'REFUTED')
        except (TypeError, ZeroDivisionError):
            p.update(value=None, status='NOT EVALUABLE')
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


# ── output ──
_clean = R37._clean
EXTRA = ['n_conv_base', 'w_conv_base'] + [f'n_fit{s}_{ek(e)}' for e in EPS for s in ('', 'ho')]
ROW_KEYS = ['config'] + list(R40.ROW_KEYS[1:]) + EXTRA


def write_outputs(res, agg, preds, verdict, gates, runtime_s):
    with open(os.path.join(_DIR, 'v40b_prereg_per_seed.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(ROW_KEYS)
        for c in res:
            for o in res[c]:
                for r in o['rows']:
                    r = dict(r, config=c)
                    wr.writerow(['' if r.get(k) is None else r.get(k) for k in ROW_KEYS])
    with open(os.path.join(_DIR, 'v40b_prereg_prediction_scorecard.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['ID', 'Tier', 'Description', 'Criterion', 'Value', 'Status'])
        for gid, key, desc in (('G0', 'g0_passed', 'Reproduction of the published v4.0 VELO rows (seeds 250-299) by configuration A1'),
                               ('G1', 'g1_passed', 'Structural and worker-state checks per configuration (seeds 350-399)'),
                               ('G2', 'g2_passed', 'Ceiling criterion')):
            wr.writerow([gid, 'Gate', desc, '', '', 'PASS' if gates[key] else 'FAIL'])
        for p in preds:
            wr.writerow([p['id'], p['tier'], p['description'], p['criterion'], p['value'], p['status']])
        wr.writerow(['OVERALL', '', 'Overall verdict', '', '', verdict])
    out = dict(config=dict(seeds=[SEEDS[0], SEEDS[-1]], calibration_seeds=[CAL_SEEDS[0], CAL_SEEDS[-1]],
                           closure_seeds=[CLOSURE_SEEDS[0], CLOSURE_SEEDS[-1]], configurations=ALLC,
                           scales=list(SCALES), ms_term_published=MS0, eps=list(EPS), x_grid=X_GRID,
                           prereg_doi='10.5281/zenodo.25147235', predecessor_doi='10.5281/zenodo.25116853'),
               gates=gates, aggregate=agg, predictions=preds, overall_verdict=verdict,
               per_seed={c: [{k: v for k, v in o.items()} for o in res[c]] for c in res}, runtime_s=runtime_s)
    with open(os.path.join(_DIR, 'v40b_prereg_results.json'), 'w') as f:
        json.dump(_clean(out), f, indent=1)


def _run_g0():
    clo = run_tasks('A', 1.0, CLOSURE_SEEDS)
    return g0_check(clo)


def closure():
    t0 = time.time()
    ok, d = _run_g0()
    out = dict(g0_passed=ok, g0=d, runtime_s=round(time.time() - t0, 1),
               note=('Closure mode: configuration A1 on the v4.0 seeds 250-299 (calibration 300-349), compared '
                     'with the published v4.0 VELO rows. No scaled configuration was run and no seed 350-449 was touched.'))
    with open(os.path.join(_DIR, 'v40b_prefreeze_closure.json'), 'w') as f:
        json.dump(_clean(out), f, indent=1)
    print(f"G0 ({d['n_rows']} rows, worker state {d['worker_state_ok']}): {'PASS' if ok else 'FAIL'}; "
          f"mismatches {d['n_mismatches']}; max rel dev {d['max_rel_deviation']:.1e}; {out['runtime_s']} s", flush=True)
    if not ok:
        with open(os.path.join(_DIR, 'v40b_g0_failure.json'), 'w') as f:
            json.dump(_clean(dict(out, mode='closure')), f, indent=1)
        sys.exit(2)


def smoke():
    """Pre-freeze seed 0 with calibration seed 1, every configuration, registered worker path.
    Pass/fail only; no value is printed or written."""
    t0 = time.time()
    with _pool() as p:
        probes = p.map(_probe, list(CONFIGS))
    ok = all(pr['ok'] for pr in probes)
    need = set(ROW_KEYS) - {'config', 'seed_i', 'cal_seed_j'}
    for arm, s in CONFIGS:
        o = run_tasks(arm, s, [0], cal_offset=1)[0]
        ok = ok and o['worker_state_ok'] and o['config'] == cname(arm, s) and all(need <= set(r) for r in o['rows']) \
            and o['n_conv_base'] > 0 and all(np.isfinite(r['ul_full']) for r in o['rows'])
    ok = ok and restore()
    print(f"Smoke test (spawn; seed i=0, calibration seed 1; configurations {', '.join(ALLC)}; "
          f"{time.time() - t0:.0f} s): {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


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
        with open(os.path.join(_DIR, 'v40b_g0_failure.json'), 'w') as f:
            json.dump(_clean(dict(g0_passed=False, g0=d0)), f, indent=1)
        print("G0 FAILED; seeds 350-449 not run. Overall verdict: NOT EVALUATED (code failure)", flush=True)
        sys.exit(2)
    res = {}
    for arm, s in CONFIGS:
        res[cname(arm, s)] = run_tasks(arm, s, SEEDS)
        print(f"Configuration {cname(arm, s)} done ({time.time() - t0:.0f} s)", flush=True)
    ok1, d1 = g1_check(res)
    ok2, d2 = g2_check(res)
    gates = dict(g0_passed=ok0, g0=d0, g1_passed=ok1, g1=d1, g2_passed=ok2, g2=d2)
    agg = aggregate(res) if (ok0 and ok1) else {}
    preds = evaluate_predictions(agg, ok0 and ok1, ok2)
    verdict = overall_verdict(gates, preds)
    write_outputs(res, agg, preds, verdict, gates, round(time.time() - t0, 1))
    print(f"G0 PASS  G1 {'PASS' if ok1 else 'FAIL'}  G2 {'PASS' if ok2 else 'FAIL'}; verdict {verdict}; "
          f"{time.time() - t0:.0f} s")


if __name__ == '__main__':
    main()
