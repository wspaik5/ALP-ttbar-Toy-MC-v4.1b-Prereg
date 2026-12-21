#!/usr/bin/env python3
"""ALP-ttbar Toy MC v4.1 -- registered runner.

Position-only (P), full (F) and two-stage (TS) material tags in the simplified LHCb VELO geometry
of v4.0, with three variants of the longitudinal fit term Delta chi^2_L (fitterm_v41.py):
  L0  as published;  L1  removed;  L2  band distance capped at 6.25 mm.
The geometry, the 17 MeV ALP, every response rule, the tags, scans, stage-1 rule and held-out
calibration are the published v4.0 code path (run_v40_prereg.py -> run_v37_prereg.py ...), imported
unchanged. One task = one evaluation seed: the published contexts of seed i and calibration seed
j = i + 100 are built once with the frozen fit term (L0); for each variant the fit term is replaced
in the worker, the x = 0 fit term of the context is recomputed with the variant, and the published
eval_row is run for arms T, M, M0 and x in {0, 25, 50, 100, 200, 400}. The pile-up fit-noise scale
tau0 is that of the published context in every variant.

Seeds     evaluation i = 500-599 (100), calibration j = i + 100 = 600-699 (new). Seeds 50-499 are excluded:
          50-449 were used by v3.5-v4.0b, and 450-457 and 460 by the v4.0c exploratory pilot.
Budgets   eps* = 0.98, 0.97, in-sample and held-out
Extras    per row (arm M only): S_fix, B_fix, UL_fix at the fixed full-tag threshold lambda >= 9
          (no mass window); per seed (L0, arm M, x = 0): median time per candidate of lambda_pos and
          of the full tag (fit term + lambda), 5 repeats. Timing values are descriptive only (no
          prediction), and are not part of any gate or exact comparison.

Gates
  G0  variant L0 through this worker path on the v4.0 seeds 250-299 (calibration seed i + 50),
      budgets 0.98/0.97/0.965, reproduces every published v4.0 VELO row (values relative 1e-9,
      thresholds and flags exactly, every (seed, arm, x) once, j = i + 50), and the L0 fit term
      equals the frozen function bit for bit on both samples of every seed.
  G1  per variant on seeds 500-599: v4.0 structural checks; every (seed, arm, x) once with
      j = i + 100; worker geometry, MS term and variant exact; stage-1 quantities (t1, t1ho, eps1,
      eps1ho, f_fit) identical across L0, L1, L2 for every row; L0 identity flag true.
  G2  ceiling: <= 5% of seeds with the two-stage optimum at lambda = 100 and B > 0, every variant,
      arm, x, budget and threshold mode.

Usage
  python run_v41_prereg.py --closure   # G0 only
  python run_v41_prereg.py --smoke     # pre-freeze seed 0 (calibration 1), pass/fail only
  python run_v41_prereg.py             # registered run (only after publication)

Pre-registration DOI: 10.5281/zenodo.25194501
Predecessors: 10.5281/zenodo.25116853 (v4.0 post-registration), 10.5281/zenodo.25177633 (v4.0b post)
"""
import os, sys, json, csv, time, hashlib, argparse
import numpy as np
import multiprocessing as mp

_DIR = os.path.dirname(os.path.abspath(__file__))
EXPECTED_MD5 = {
    'run_v40b_prereg.py':      '4499a494f8142e92b10aec87c9dfab7f',
    'run_v40_prereg.py':       'ce0ad3efd67139daa8af785354ce93dd',
    'v40_prereg_per_seed.csv': 'f83809a9e18ec1402ba38771b3cbf2e8',
}
for fname, expected in EXPECTED_MD5.items():
    actual = hashlib.md5(open(os.path.join(_DIR, fname), 'rb').read()).hexdigest()
    if actual != expected:
        sys.exit(f"FATAL: MD5 mismatch for {fname} ({actual} != {expected}).")

sys.path.insert(0, _DIR)
import run_v40b_prereg as R4b          # verifies run_v40 and, through it, v3.7-v3.2 and frozen modules
from run_v40b_prereg import R40, R37, R35, R33, G, endcap_sim
import fitterm_v33 as ft
import fitterm_v41 as FV
import mtag_v24
import run_v32_prereg as v32
MS0 = R4b.MS0
FIT_MD5 = hashlib.md5(open(os.path.join(_DIR, 'fitterm_v41.py'), 'rb').read()).hexdigest()
print(f"v4.0b runner verified (MD5); fitterm_v41.py md5 {FIT_MD5}.")

# ── Pre-registered parameters ──
SEEDS = list(range(500, 600))
CAL_OFFSET = 100
CAL_SEEDS = [i + CAL_OFFSET for i in SEEDS]           # 600-699
CLOSURE_SEEDS = list(R40.SEEDS)                       # 250-299
CLOSURE_CAL = 50
EARLIER_SEEDS = list(range(50, 500))                 # v3.5-v4.0b: 50-449; v4.0c pilot: 450-457, 460
X_GRID = list(R40.X_GRID)
ARMS = ('T', 'M', 'M0')
EPS = (0.98, 0.97)
EPS_G0 = tuple(R40.EPS)                               # (0.98, 0.97, 0.965)
VARIANTS = FV.VARIANTS
T_FIX = 9.0
N_TIME = 5
T_MAX, CEIL_FRAC, REL_TOL = 100.0, 0.05, 1e-9
ek = R37.ek

C1_LIMIT = 1.0      # R_UL(L0, M, x=0) < 1
C3_LIMIT = 0.005    # |R_UL(L2) - R_UL(L0)|
C4_LIMIT = 1.01     # rho_ho(0.97), L0, arm M, every x <= 200
S1_REF, S1_LIMIT = 0.8293887583, 0.02   # mean f_fit_ho(0.97) of the 50 published v4.0 seeds 250-299 (L0, M, x=0)
S2_LIMIT = 1.10     # R_UL(L0, T, x=0) > 1.10
S3_DROP = 0.10      # R_UL(L1, T, x=0) < R_UL(L0, T, x=0) - 0.10
S4_LIMIT = 1.005    # rho_ho(0.98), L0, M, x=0
S5_LIMIT = 1.01     # rho_ho(0.97), x=0, every variant


class StateError(RuntimeError):
    pass


def set_state(variant):
    ok_geo = R40.set_geometry(G.VELO)[0]
    endcap_sim.MS_TERM = MS0
    st = FV.install(variant)
    return ok_geo and endcap_sim.MS_TERM == MS0 and st['variant'] == variant and \
        st['frozen_function'] == (variant == 'L0')


def state_ok(variant):
    st = FV.state()
    return (G.state() == G.expected_state(G.VELO) and endcap_sim.MS_TERM == MS0 and st['variant'] == variant
            and st['frozen_function'] == (variant == 'L0'))


def restore():
    FV.install('L0')
    endcap_sim.MS_TERM = MS0
    return R40.set_geometry(R40.REF)[0]


def identity_l0(ctx):
    """L0 replica equals the frozen fit term bit for bit on both samples."""
    return all(np.array_equal(FV.dchi2_variant(ctx[k], 'L0')[0], FV.ORIGINAL(ctx[k])[0]) for k in ('conv', 'sig'))


def variant_ctx(ctx, variant):
    c = dict(ctx)
    c['dchi2_c0'] = FV.dchi2_variant(ctx['conv'], variant)[0]
    c['dchi2_s0'] = FV.dchi2_variant(ctx['sig'], variant)[0]
    return c


def fixed_threshold(ctx, x):
    conv, sig, lam_c, lam_s, lp_c, lp_s, rem_full, rem_pos = R35.tag_arrays('M', ctx, x)
    tf = R35.trimmed(conv, rem_full)
    S = float(sig['w'][sig['base'] & (lam_s >= T_FIX)].sum())
    B = float(tf['w'][tf['base'] & (lam_c >= T_FIX)].sum())
    ul = max(3.0, 2.0 * np.sqrt(B)) / S if S > 0 else float('inf')
    return S, B, ul


def timing(ctx):
    conv = ctx['conv']
    n = len(conv['z'])
    tp, tf = [], []
    for _ in range(N_TIME):
        t0 = time.perf_counter(); v32.compute_lam_pos(conv['zm'], conv['sz']); tp.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        d = ft.dchi2_3d(conv, 'measured'); mtag_v24.lam(conv['zm'], conv['sz'], d)
        tf.append(time.perf_counter() - t0)
    return dict(n_cand=n, t_pos_us=float(np.median(tp)) / n * 1e6, t_full_us=float(np.median(tf)) / n * 1e6)


def run_seed(i, cal_offset, eps, variants, extras=True):
    t0 = time.time()
    if not set_state('L0'):
        raise StateError(f"worker {os.getpid()}: state mismatch before seed {i}")
    ctx = R33.make_context(i)
    ctx_cal = R33.make_context(i + cal_offset)
    ident = identity_l0(ctx) and identity_l0(ctx_cal)
    out = dict(seed_i=i, cal_seed_j=i + cal_offset, identity_l0=ident, rows={}, extras={})
    if extras:
        out['timing'] = timing(ctx)
    for v in variants:
        if not set_state(v):
            raise StateError(f"worker {os.getpid()}: state mismatch before variant {v}")
        cv, cc = variant_ctx(ctx, v), variant_ctx(ctx_cal, v)
        rows = [R37.eval_row(arm, cv, x, eps, True, cc, eps) for arm in ARMS for x in X_GRID]
        for r in rows:
            r['seed_i'] = i
            r['cal_seed_j'] = i + cal_offset
            r['variant'] = v
        if extras:
            out['extras'][v] = {x: dict(zip(('S_fix', 'B_fix', 'UL_fix'), fixed_threshold(cv, x))) for x in X_GRID}
        if not state_ok(v):
            raise StateError(f"worker {os.getpid()}: state changed during seed {i}, variant {v}")
        out['rows'][v] = rows
    FV.install('L0')
    out['worker_state_ok'] = True
    out['ms_term'] = endcap_sim.MS_TERM
    out['time_s'] = round(time.time() - t0, 1)
    return out


def _task(args):
    mode, i = args
    if mode == 'closure':
        return run_seed(i, CLOSURE_CAL, EPS_G0, ('L0',), extras=False)
    if mode == 'smoke':
        return run_seed(i, 1, EPS, VARIANTS)
    return run_seed(i, CAL_OFFSET, EPS, VARIANTS)


def _probe(v):
    ok = set_state(v)
    return dict(ok=ok, state=G.state(), ms=endcap_sim.MS_TERM, fv=FV.state())


START_METHOD = 'spawn'


def _pool():
    return mp.get_context(START_METHOD).Pool(min(os.cpu_count() or 1, 8))


def run_tasks(mode, seeds):
    try:
        with _pool() as p:
            return p.map(_task, [(mode, i) for i in seeds])
    except StateError as e:
        with open(os.path.join(_DIR, 'v41_state_failure.json'), 'w') as f:
            json.dump(dict(mode=mode, error=str(e)), f, indent=1)
        print(f"STATE FAILURE ({e}); run stopped.", flush=True)
        sys.exit(2)


# ── row checks ──
def rows_exact(per_seed, v, seeds, cal_offset):
    keys = [(r.get('seed_i'), r.get('arm'), r.get('x')) for o in per_seed for r in o['rows'][v]]
    want = {(i, a, x) for i in seeds for a in ARMS for x in X_GRID}
    unique_ok = len(keys) == len(set(keys)) and set(keys) == want
    seeds_ok = sorted(o['seed_i'] for o in per_seed) == list(seeds)
    cal_ok = all(o.get('cal_seed_j') == o['seed_i'] + cal_offset
                 and all(r.get('seed_i') == o['seed_i'] and r.get('cal_seed_j') == o['seed_i'] + cal_offset
                         and r.get('variant') == v for r in o['rows'][v]) for o in per_seed)
    return unique_ok and seeds_ok and cal_ok, dict(rows_unique_and_complete=unique_ok, seeds_exact=seeds_ok,
                                                    cal_and_variant_ok=cal_ok)


# ── G0 ──
def g0_check(per_seed):
    flat = [dict(seed_i=o['seed_i'], cal_seed_j=o['cal_seed_j'], rows=o['rows']['L0']) for o in per_seed]
    bad, mx = R4b.g0_compare(flat, R4b.load_v40V())
    rows_ok, rd = rows_exact(per_seed, 'L0', CLOSURE_SEEDS, CLOSURE_CAL)
    ident = all(o.get('identity_l0') is True for o in per_seed)
    st = all(o.get('worker_state_ok') is True and o.get('ms_term') == MS0 for o in per_seed)
    n = sum(len(o['rows']['L0']) for o in per_seed)
    ok = rows_ok and ident and st and not bad and n == len(CLOSURE_SEEDS) * len(ARMS) * len(X_GRID)
    return ok, dict(n_rows=n, row_checks=rd, identity_l0=ident, worker_state_ok=st, n_mismatches=len(bad),
                    mismatches=bad[:20], max_rel_deviation=mx)


# ── G1, G2 ──
STAGE1 = [f'{p}{s}_{ek(e)}' for e in EPS for p, s in (('t1', ''), ('eps1', ''), ('ffit', ''), ('t1', 'ho'),
                                                      ('eps1', 'ho'), ('ffit', 'ho'))]


def g1_variant(per_seed, v):
    rows = [r for o in per_seed for r in o['rows'][v]]
    modes = [(e, '') for e in EPS] + [(e, 'ho') for e in EPS]
    eps_ok = all(r[f'eps1_{ek(e)}'] >= e for r in rows for e in EPS)
    ord_ok = all(r[f'ffit_{ek(EPS[0])}'] >= r[f'ffit_{ek(EPS[1])}'] for r in rows)
    scan_ok = all(np.isfinite(r['scanw_dev']) and r['scanw_dev'] <= 1e-12 and r['scanw_same_t'] for r in rows)
    ell_ok = all(np.isfinite(r[f'ell{s}_{ek(e)}']) and 0.0 <= r[f'ell{s}_{ek(e)}'] <= 1.0 for r in rows for e, s in modes)
    keys = ['ul_full', 'ul_pos'] + [f'{p}{s}_{ek(e)}' for e, s in modes for p in ('ul2s', 'ffit', 't1')]
    finite_ok = all(np.isfinite(float(r[k])) for r in rows for k in keys)
    bdev, bfin = 0.0, True
    for r in rows:
        for e, s in modes:
            ell = r[f'ell{s}_{ek(e)}']
            if ell < 1.0:
                bound = r['ul_full'] / (1.0 - ell)
                dv = (r[f'ul2s{s}_{ek(e)}'] - bound) / bound
                bfin = bfin and bool(np.isfinite(dv))
                if np.isfinite(dv):
                    bdev = max(bdev, dv)
    bound_ok = bfin and bdev <= REL_TOL
    cal_ok = all(r[f't1ho_in_cal_{ek(e)}'] for r in rows for e in EPS)
    rows_ok, rd = rows_exact(per_seed, v, SEEDS, CAL_OFFSET)
    cal_seeds = sorted(o['cal_seed_j'] for o in per_seed)
    disjoint_ok = (cal_seeds == CAL_SEEDS and not (set(SEEDS + cal_seeds) & set(EARLIER_SEEDS))
                   and not (set(SEEDS) & set(cal_seeds)))
    st = all(o.get('worker_state_ok') is True and o.get('ms_term') == MS0 and o.get('identity_l0') is True
             for o in per_seed)
    ok = all((eps_ok, ord_ok, scan_ok, ell_ok, finite_ok, bound_ok, cal_ok, rows_ok, disjoint_ok, st))
    return ok, dict(eps1_meets_target=eps_ok, ffit_ordered=ord_ok, scanw_ok=scan_ok, ell_in_range=ell_ok,
                    finite=finite_ok, max_bound_excess=bdev, bound_ok=bound_ok, heldout_from_calibration=cal_ok,
                    row_checks=rd, seeds_disjoint=disjoint_ok, worker_state_and_identity=st)


def stage1_identical(per_seed):
    for o in per_seed:
        base = {(r['arm'], r['x']): r for r in o['rows']['L0']}
        for v in VARIANTS[1:]:
            for r in o['rows'][v]:
                q = base.get((r['arm'], r['x']))
                if q is None or any(not (r[k] == q[k]) for k in STAGE1):
                    return False
    return True


def g1_check(per_seed):
    d = {v: g1_variant(per_seed, v) for v in VARIANTS}
    s1 = stage1_identical(per_seed)
    return all(x[0] for x in d.values()) and s1, dict(stage1_identical_across_variants=s1,
                                                       **{v: x[1] for v, x in d.items()})


def g2_check(per_seed):
    fr = {}
    n = len(per_seed)
    for v in VARIANTS:
        for arm in ARMS:
            for x in X_GRID:
                rs = [r for o in per_seed for r in o['rows'][v] if r['arm'] == arm and r['x'] == x]
                for e in EPS:
                    for s in ('', 'ho'):
                        k = ek(e)
                        fr[f'{v},{arm},{x},2s{s}_{k}'] = sum(
                            1 for r in rs if r[f't2s{s}_{k}'] == T_MAX and r[f'B2s{s}_{k}'] > 0) / n
    worst = max(fr.values())
    return worst <= CEIL_FRAC, dict(worst_fraction=worst, limit=CEIL_FRAC, fractions=fr)


# ── aggregation, predictions, verdict ──
_ms = R4b._ms


def aggregate(per_seed):
    agg = {}
    for v in VARIANTS:
        for arm in ARMS:
            for x in X_GRID:
                rs = [r for o in per_seed for r in o['rows'][v] if r['arm'] == arm and r['x'] == x]
                a = {}
                for name, vals in (('R_UL', [r['ul_pos'] / r['ul_full'] for r in rs]),
                                   ('ul_full', [r['ul_full'] for r in rs]), ('ul_pos', [r['ul_pos'] for r in rs]),
                                   ('B_full', [r['B_full'] for r in rs]), ('S_full', [r['S_full'] for r in rs]),
                                   ('B_pos', [r['B_pos'] for r in rs]), ('S_pos', [r['S_pos'] for r in rs])):
                    a[name], a[name + '_sd'] = _ms(vals)
                for e in EPS:
                    for s in ('', 'ho'):
                        k = ek(e)
                        e1 = f'eps1_{k}' if s == '' else f'eps1ho_{k}'
                        for name, vals in ((f'rho{s}_{k}', [r[f'ul2s{s}_{k}'] / r['ul_full'] for r in rs]),
                                           (f'ffit{s}_{k}', [r[f'ffit{s}_{k}'] for r in rs]),
                                           (f'ell{s}_{k}', [r[f'ell{s}_{k}'] for r in rs]), (e1, [r[e1] for r in rs])):
                            a[name], a[name + '_sd'] = _ms(vals)
                if arm == 'M':
                    for q in ('S_fix', 'B_fix', 'UL_fix'):
                        a[q], a[q + '_sd'] = _ms([o['extras'][v][x][q] for o in per_seed])
                agg[f'var={v},arm={arm},x={x}'] = a
    t = [o['timing'] for o in per_seed]
    agg['timing'] = dict(t_pos_us=float(np.median([d['t_pos_us'] for d in t])),
                         t_full_us=float(np.median([d['t_full_us'] for d in t])),
                         n_cand=float(np.mean([d['n_cand'] for d in t])))
    return agg


D = R4b.D


def V(agg, v, k, x=0, arm='M'):
    return R4b._r(agg.get(f'var={v},arm={arm},x={x}', {}).get(k, float('nan')))


XLOW = [x for x in X_GRID if x <= 200]

PRED_SPEC = [
    ('C1', 'Core', 'The position-only tag gives a lower toy UL proxy than the full tag (replication of v4.0)',
     'mean UL_pos/UL_full < 1 (L0, arm M, x = 0)'),
    ('C2', 'Core', 'Removing the longitudinal fit term closes the gap between the position-only and the full tag',
     '|R_UL(L1) - 1| < |R_UL(L0) - 1| (arm M, x = 0)'),
    ('C3', 'Core', 'Capping the band distance at 6.25 mm leaves the comparison practically unchanged',
     '|R_UL(L2) - R_UL(L0)| < 0.005 (arm M, x = 0)'),
    ('C4', 'Core', 'The 3% held-out two-stage cost stays under 1% at every overlay up to x = 200',
     'rho_ho(0.97) < 1.01 for x = 0, 25, 50, 100, 200 (L0, arm M)'),
    ('S1', 'Secondary', 'The full-fit fraction replicates v4.0', '|f_fit^ho(0.97) - 0.8293887583| < 0.02 (L0, M, x = 0)'),
    ('S2', 'Secondary', 'With the true-z fit term (arm T) the full tag is clearly better than the position-only tag',
     'R_UL(L0, arm T, x = 0) > 1.10'),
    ('S3', 'Secondary', 'In arm T, removing the longitudinal term removes most of that advantage',
     'R_UL(L1, T, x = 0) < R_UL(L0, T, x = 0) - 0.10'),
    ('S4', 'Secondary', 'The 2% held-out cost stays under 0.5%', 'rho_ho(0.98) < 1.005 (L0, M, x = 0)'),
    ('S5', 'Secondary', 'The 3% held-out cost stays under 1% in every variant', 'rho_ho(0.97) < 1.01 for L0, L1, L2 (M, x = 0)'),
    ('D1', 'Diagnostic', 'Capping the band distance changes the comparison little at every overlay',
     '|R_UL(L2) - R_UL(L0)| < 0.005 for every x (arm M)'),
    ('D2', 'Diagnostic', 'The sign of R_UL - 1 changes at least once over the overlay grid',
     'L0, arm M, x = 0 ... 400: rounded R_UL < 1 at some x and > 1 at another; values equal to 1 count as neither'),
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
                v = V(agg, 'L0', 'R_UL'); ok = v < C1_LIMIT; val = v
            elif pid == 'C2':
                a, b = V(agg, 'L1', 'R_UL'), V(agg, 'L0', 'R_UL')
                g1, g0 = D(abs(a - 1)), D(abs(b - 1)); ok = g1 < g0; val = [a, b, g1, g0]
            elif pid == 'C3':
                a, b = V(agg, 'L2', 'R_UL'), V(agg, 'L0', 'R_UL'); d = D(abs(a - b)); ok = d < C3_LIMIT; val = [a, b, d]
            elif pid == 'C4':
                v = [V(agg, 'L0', 'rhoho_0.970', x=x) for x in XLOW]; ok = all(t < C4_LIMIT for t in v); val = v
            elif pid == 'S1':
                v = V(agg, 'L0', 'ffitho_0.970'); d = D(abs(v - S1_REF)); ok = d < S1_LIMIT; val = [v, d]
            elif pid == 'S2':
                v = V(agg, 'L0', 'R_UL', arm='T'); ok = v > S2_LIMIT; val = v
            elif pid == 'S3':
                a, b = V(agg, 'L1', 'R_UL', arm='T'), V(agg, 'L0', 'R_UL', arm='T')
                d = D(b - a); ok = d > S3_DROP; val = [a, b, d]
            elif pid == 'S4':
                v = V(agg, 'L0', 'rhoho_0.980'); ok = v < S4_LIMIT; val = v
            elif pid == 'S5':
                v = [V(agg, w, 'rhoho_0.970') for w in VARIANTS]; ok = all(t < S5_LIMIT for t in v); val = v
            elif pid == 'D1':
                v = [D(abs(V(agg, 'L2', 'R_UL', x=x) - V(agg, 'L0', 'R_UL', x=x))) for x in X_GRID]
                ok = all(t < C3_LIMIT for t in v); val = v
            elif pid == 'D2':
                sg = [np.sign(D(V(agg, 'L0', 'R_UL', x=x) - 1)) for x in X_GRID]
                ok = (-1.0 in sg) and (1.0 in sg); val = [V(agg, 'L0', 'R_UL', x=x) for x in X_GRID]
            p.update(value=val, status='CONFIRMED' if ok else 'REFUTED')
        except (TypeError, ZeroDivisionError, KeyError):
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
    if st['C1'] == 'REFUTED' and st['C2'] == 'REFUTED':
        return 'NOT SUPPORTED'
    return 'PARTIAL'


# ── output ──
_clean = R37._clean
ROW_KEYS = ['variant', 'seed_i', 'cal_seed_j', 'arm', 'x', 'ul_full', 't_full', 'B_full', 'S_full', 'ul_pos', 't_pos',
            'B_pos', 'S_pos', 'scanw_dev', 'scanw_same_t', 'K_w'] + \
           [f'{p}_{ek(e)}' for e in EPS for p in ('t1', 'eps1', 'ffit', 'ul2s', 't2s', 'B2s', 'S2s', 'lost_w',
                                                   'lostin_w', 'rem_w', 'remin_w', 'ell')] + \
           [f'{p}_{ek(e)}' for e in EPS for p in ('t1ho', 'eps1cal', 't1ho_in_cal', 'eps1ho', 'ffitho', 'ul2sho', 't2sho',
                                                   'B2sho', 'S2sho', 'lost_who', 'lostin_who', 'rem_who', 'remin_who',
                                                   'ellho')] + ['S_fix', 'B_fix', 'UL_fix']


def write_outputs(per_seed, agg, preds, verdict, gates, runtime_s):
    with open(os.path.join(_DIR, 'v41_prereg_per_seed.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(ROW_KEYS)
        for o in per_seed:
            for v in VARIANTS:
                for r in o['rows'][v]:
                    r = dict(r)
                    if r['arm'] == 'M':
                        r.update(o['extras'][v][r['x']])
                    wr.writerow(['' if r.get(k) is None else r.get(k) for k in ROW_KEYS])
    with open(os.path.join(_DIR, 'v41_prereg_timing.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['seed_i', 'n_cand', 't_pos_us', 't_full_us'])
        for o in per_seed:
            t = o['timing']; wr.writerow([o['seed_i'], t['n_cand'], t['t_pos_us'], t['t_full_us']])
    with open(os.path.join(_DIR, 'v41_prereg_prediction_scorecard.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['ID', 'Tier', 'Description', 'Criterion', 'Value', 'Status'])
        for gid, key, desc in (('G0', 'g0_passed', 'Reproduction of the published v4.0 VELO rows (seeds 250-299) with variant L0'),
                               ('G1', 'g1_passed', 'Structural, worker-state and stage-1 identity checks (seeds 500-599)'),
                               ('G2', 'g2_passed', 'Ceiling criterion')):
            wr.writerow([gid, 'Gate', desc, '', '', 'PASS' if gates[key] else 'FAIL'])
        for p in preds:
            wr.writerow([p['id'], p['tier'], p['description'], p['criterion'], p['value'], p['status']])
        wr.writerow(['OVERALL', '', 'Overall verdict', '', '', verdict])
    out = dict(config=dict(seeds=[SEEDS[0], SEEDS[-1]], calibration_seeds=[CAL_SEEDS[0], CAL_SEEDS[-1]],
                           closure_seeds=[CLOSURE_SEEDS[0], CLOSURE_SEEDS[-1]], variants=list(VARIANTS),
                           d_cap_mm=FV.D_CAP, eps=list(EPS), x_grid=X_GRID, t_fix=T_FIX,
                           fitterm_v41_md5=FIT_MD5, prereg_doi='10.5281/zenodo.25194501'),
               gates=gates, aggregate=agg, predictions=preds, overall_verdict=verdict, runtime_s=runtime_s)
    with open(os.path.join(_DIR, 'v41_prereg_results.json'), 'w') as f:
        json.dump(_clean(out), f, indent=1)


def closure():
    t0 = time.time()
    res = run_tasks('closure', CLOSURE_SEEDS)
    ok, d = g0_check(res)
    out = dict(g0_passed=ok, g0=d, runtime_s=round(time.time() - t0, 1),
               note=('Closure mode: variant L0 on the v4.0 seeds 250-299 (calibration i + 50), compared with the '
                     'published v4.0 VELO rows. No variant L1/L2 and no seed 500-699 was run.'))
    with open(os.path.join(_DIR, 'v41_prefreeze_closure.json'), 'w') as f:
        json.dump(_clean(out), f, indent=1)
    print(f"G0 ({d['n_rows']} rows, identity {d['identity_l0']}, state {d['worker_state_ok']}): "
          f"{'PASS' if ok else 'FAIL'}; mismatches {d['n_mismatches']}; max rel dev {d['max_rel_deviation']:.1e}; "
          f"{out['runtime_s']} s", flush=True)
    return ok, d


def smoke():
    t0 = time.time()
    with _pool() as p:
        probes = p.map(_probe, list(VARIANTS))
    ok = all(pr['ok'] and pr['fv']['variant'] == v for pr, v in zip(probes, VARIANTS))
    o = run_tasks('smoke', [0])[0]
    need = set(ROW_KEYS) - {'variant', 'seed_i', 'cal_seed_j', 'S_fix', 'B_fix', 'UL_fix'}
    ok = ok and o['identity_l0'] and o['worker_state_ok'] and all(
        need <= set(r) for v in VARIANTS for r in o['rows'][v]) and stage1_identical([o]) and \
        all(np.isfinite(o['extras'][v][x]['UL_fix']) for v in VARIANTS for x in X_GRID) and \
        o['timing']['t_full_us'] > 0
    ok = ok and restore()
    print(f"Smoke test (spawn; seed i=0, calibration seed 1; variants {', '.join(VARIANTS)}; "
          f"{time.time() - t0:.0f} s): {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--closure', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.smoke:
        return smoke()
    t0 = time.time()
    ok0, d0 = closure()
    if a.closure:
        sys.exit(0 if ok0 else 2)
    if not ok0:
        with open(os.path.join(_DIR, 'v41_g0_failure.json'), 'w') as f:
            json.dump(_clean(dict(g0_passed=False, g0=d0)), f, indent=1)
        print("G0 FAILED; seeds 500-699 not run. Overall verdict: NOT EVALUATED (code failure)", flush=True)
        sys.exit(2)
    per_seed = run_tasks('registered', SEEDS)
    print(f"Seeds 500-599 done ({time.time() - t0:.0f} s)", flush=True)
    ok1, d1 = g1_check(per_seed)
    ok2, d2 = g2_check(per_seed)
    gates = dict(g0_passed=ok0, g0=d0, g1_passed=ok1, g1=d1, g2_passed=ok2, g2=d2)
    agg = aggregate(per_seed) if ok1 else {}
    preds = evaluate_predictions(agg, ok0 and ok1, ok2)
    verdict = overall_verdict(gates, preds)
    write_outputs(per_seed, agg, preds, verdict, gates, round(time.time() - t0, 1))
    print(f"G0 PASS  G1 {'PASS' if ok1 else 'FAIL'}  G2 {'PASS' if ok2 else 'FAIL'}; verdict {verdict}; "
          f"{time.time() - t0:.0f} s")


if __name__ == '__main__':
    main()
