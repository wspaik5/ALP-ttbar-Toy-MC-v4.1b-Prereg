#!/usr/bin/env python3
"""ALP-ttbar Toy MC v3.7 -- registered runner.

Fine loss-budget scan between 3% and 5% of the two-stage scheme (lambda_pos pre-filter,
then the full material tag on the survivors), and the same scheme with the stage-1
threshold calibrated on an independent (held-out) sample.

Evaluation seeds i = 150-199 (new). Calibration seeds j = i + 50 = 200-249 (new): for each
evaluation seed i, arm and overlay x, the held-out stage-1 threshold is set on the signal
of seed j alone and then applied unchanged to seed i. Arms T, M, M0, overlay grid
x in {0, 25, 50, 100, 200, 400} and the threshold grid are those of v3.4-v3.6; the tag,
scan and threshold rule are the published v3.5/v3.6 functions, imported unchanged.
No pilot: no v3.7 quantity was computed on any registered seed before the freeze.

Gates
  G0  reproduction: on seeds 100-149 this code path reproduces the published v3.6
      per-seed rows (full tag, lambda_pos, in-sample two-stage and lost-signal location at
      eps* = 0.98, 0.97, 0.95) -- relative 1e-9; thresholds (t_full, t_pos, stage-1 t1,
      stage-2 t2s) exactly identical; a NaN, a missing
      value or a finite/non-finite mismatch is a failure. Only published quantities are
      computed on seeds 100-149. If G0 fails, the details are written to
      v37_g0_failure.json and the run stops (exit code 2) before any seed 150-249 is run.
  G1  structure on seeds 150-199 (calibration 200-249): in-sample eps1 >= eps*; in-sample
      f_fit non-increasing as eps* decreases; window-tracking scan equals the published
      scan; 0 <= ell <= 1; UL_2s <= UL_full / (1 - ell) for in-sample and held-out
      thresholds (relative 1e-9; holds by construction); each held-out threshold is a
      lambda_pos value of the calibration seed's base signal and equals the published
      threshold rule applied to that seed; evaluation and calibration seeds are disjoint.
  G2  ceiling: for every arm, x, eps* and threshold mode, at most 5% of seeds with the
      two-stage optimum at lambda = 100 and background left.

Usage
  python run_v37_prereg.py --closure   # G0 only (seeds 100-149, published quantities only)
  python run_v37_prereg.py --smoke     # code-path test on pre-freeze seeds 0 / 1; pass/fail only
  python run_v37_prereg.py             # registered run (G0, then seeds 150-199 / 200-249)

Pre-registration DOI: 10.5281/zenodo.24975644
Predecessor: 10.5281/zenodo.24964324 (v3.6 post-registration)
"""

import os, sys, json, csv, time, hashlib, argparse
import numpy as np
from multiprocessing import Pool

_DIR = os.path.dirname(os.path.abspath(__file__))
EXPECTED_MD5 = {
    'run_v36_prereg.py':       '895a95d97171ca22901b1b0e47508a7b',
    'v36_prereg_per_seed.csv': '1091143a097c1998b06cc7f01820cebb',
}
for fname, expected in EXPECTED_MD5.items():
    actual = hashlib.md5(open(os.path.join(_DIR, fname), 'rb').read()).hexdigest()
    if actual != expected:
        sys.exit(f"FATAL: MD5 mismatch for {fname} ({actual} != {expected}).")

sys.path.insert(0, _DIR)
import run_v36_prereg as R36          # verifies v3.5 and, through it, v3.4-v3.2 and frozen modules
from run_v36_prereg import R35, R33
print("v3.6 module and reference data verified (MD5).")

# ── Pre-registered parameters ──
SEEDS = list(range(150, 200))                       # evaluation, new
CAL_OFFSET = 50
CAL_SEEDS = [i + CAL_OFFSET for i in SEEDS]         # calibration, new (200-249)
CLOSURE_SEEDS = list(R36.SEEDS)                     # 100-149, published v3.6
X_GRID = list(R36.X_GRID)
ARMS = ('T', 'M', 'M0')
EPS_IN = (0.98, 0.97, 0.965, 0.96, 0.955, 0.95)    # in-sample threshold (as v3.5/v3.6)
EPS_HO = (0.97, 0.965, 0.96, 0.955, 0.95)          # held-out threshold
EPS_V36 = (0.98, 0.97, 0.95)                        # published v3.6 budgets reproduced in G0
T_MAX, CEIL_FRAC, REL_TOL = 100.0, 0.05, 1e-9

C2_LIMIT = 1.005   # rho(0.965), x = 0
C3_LIMIT = 1.01    # rho_ho(0.97), x = 0
C4_LIMIT = 0.965   # eps1_ho(0.97), x = 0
S2_LIMIT = 0.50    # in-band share of lost signal, eps* = 0.96 (>)
S3_LIMIT = 0.50    # same, eps* = 0.95 (<)
S4_LIMIT = 1.01    # rho(0.95) (>)
S5_LIMIT = 0.30    # ffit_ho(0.97)
S6_LIMIT = 0.002   # |rho_ho(0.97) - rho(0.97)|
D2_LIMIT = 0.005   # |eps1_ho - eps*| for every held-out budget


def ek(e):
    return f'{e:.3f}'


def two_stage(sig, conv, rem_full, lam_s, lam_c, lp_s, lp_c, t1, keep, inb):
    """Two-stage evaluation at a given stage-1 threshold t1 (published v3.5 arithmetic)."""
    w = sig['w']
    nb = int(conv['base'].sum())
    ffit = float((conv['base'] & (lp_c >= t1)).sum()) / nb
    s2 = R35.scan1(R35.trimmed(sig, np.array([], int), lp_s >= t1),
                   R35.trimmed(conv, rem_full, lp_c >= t1), lam_s, lam_c)
    base = sig['base']
    epsa = float(w[base & (lp_s >= t1)].sum() / w[base].sum())
    d = dict(ffit=ffit, ul2s=s2['limit'], t2s=s2['t'], B2s=s2['B'], S2s=s2['S'], epsa=epsa)
    if keep is not None:
        cut = lp_s < t1
        lost = keep & cut
        rem = base & cut
        d.update(lost_w=float(w[lost].sum()), lostin_w=float(w[lost & inb].sum()),
                 rem_w=float(w[rem].sum()), remin_w=float(w[rem & inb].sum()))
        K = float(w[keep].sum())
        d['ell'] = d['lost_w'] / K if K > 0 else float('nan')
    return d


def eval_row(arm, ctx, x, eps_in, location=True, ctx_cal=None, eps_ho=()):
    conv, sig, lam_c, lam_s, lp_c, lp_s, rem_full, rem_pos = R35.tag_arrays(arm, ctx, x)
    tf = R35.trimmed(conv, rem_full)
    sf = R35.scan1(sig, tf, lam_s, lam_c)
    sp = R35.scan1(sig, R35.trimmed(conv, rem_pos), lp_s, lp_c)
    row = dict(arm=arm, x=x, ul_full=sf['limit'], t_full=sf['t'], B_full=sf['B'], S_full=sf['S'],
               ul_pos=sp['limit'], t_pos=sp['t'], B_pos=sp['B'], S_pos=sp['S'])
    keep = inb = None
    if location:
        sw = R36.scan1w(sig, tf, lam_s, lam_c)
        row['scanw_dev'] = abs(sw['limit'] - sf['limit']) / sf['limit']
        row['scanw_same_t'] = (sw['t'] == sf['t'])
        keep = sw['sel']
        inb = R36.in_band(sig['z'])
        row['K_w'] = float(sig['w'][keep].sum())
    for e in eps_in:
        t1, e1 = R35.stage1_threshold(lp_s, sig['w'], sig['base'], e)
        d = two_stage(sig, conv, rem_full, lam_s, lam_c, lp_s, lp_c, t1, keep, inb)
        k = ek(e)
        row.update({f't1_{k}': t1, f'eps1_{k}': e1})
        row.update({f'{n}_{k}': v for n, v in d.items() if n != 'epsa'})
    if eps_ho:
        _, sig_c, _, _, _, lp_s_c, _, _ = R35.tag_arrays(arm, ctx_cal, x)
        cal_vals = set(np.unique(lp_s_c[sig_c['base']]).tolist())
        for e in eps_ho:
            t1h, e1c = R35.stage1_threshold(lp_s_c, sig_c['w'], sig_c['base'], e)
            d = two_stage(sig, conv, rem_full, lam_s, lam_c, lp_s, lp_c, t1h, keep, inb)
            k = ek(e)
            row.update({f't1ho_{k}': t1h, f'eps1cal_{k}': e1c, f't1ho_in_cal_{k}': t1h in cal_vals,
                        f'eps1ho_{k}': d['epsa']})
            row.update({f'{n}ho_{k}': v for n, v in d.items() if n != 'epsa'})
    return row


def run_seed(i, eps_in=EPS_IN, location=True, eps_ho=EPS_HO, cal_offset=CAL_OFFSET):
    t0 = time.time()
    ctx = R33.make_context(i)
    ctx_cal = R33.make_context(i + cal_offset) if eps_ho else None
    rows = [eval_row(arm, ctx, x, eps_in, location, ctx_cal, eps_ho) for arm in ARMS for x in X_GRID]
    for r in rows:
        r['seed_i'] = i
        r['cal_seed_j'] = i + cal_offset if eps_ho else None
    return dict(seed_i=i, cal_seed_j=(i + cal_offset if eps_ho else None), rows=rows,
                time_s=round(time.time() - t0, 1))


def _registered(i):
    return run_seed(i)


def _closure(i):
    return run_seed(i, EPS_V36, True, ())


# ── Gates ──
_V36_K = lambda e: R36.ek(e)
G0_PAIRS = ([(k, k) for k in ('ul_full', 'B_full', 'S_full', 'ul_pos', 'B_pos', 'S_pos', 'K_w')] +
            [(f'{p}_{ek(e)}', f'{p}_{_V36_K(e)}') for e in EPS_V36
             for p in ('eps1', 'ffit', 'ul2s', 'B2s', 'S2s', 'lost_w', 'lostin_w', 'rem_w', 'remin_w', 'ell')])
G0_T = [('t_full', 't_full'), ('t_pos', 't_pos')] + [(f't2s_{ek(e)}', f't2s_{_V36_K(e)}') for e in EPS_V36]
G0_T1 = [(f't1_{ek(e)}', f't1_{_V36_K(e)}') for e in EPS_V36]     # stage-1 thresholds: exact equality


def _tval(s):
    return None if s in ('', 'None') else float(s)


def _fval(v):
    """Numeric value for G0; a missing or empty entry becomes NaN, which never matches."""
    if v is None or v == '':
        return float('nan')
    return float(v)


def g0_check(per_seed):
    ref = {}
    with open(os.path.join(_DIR, 'v36_prereg_per_seed.csv')) as f:
        for r in csv.DictReader(f):
            ref[(int(r['seed_i']), r['arm'], int(r['x']))] = r
    bad, mx = [], 0.0
    for o in per_seed:
        for r in o['rows']:
            q = ref.get((o['seed_i'], r['arm'], r['x']))
            if q is None:
                bad.append((o['seed_i'], r['arm'], r['x'], 'missing')); continue
            for k, kq in G0_PAIRS:
                a, b = _fval(r.get(k)), _fval(q.get(kq))
                if a == b:                                   # identical, including +-inf
                    continue
                if not (np.isfinite(a) and np.isfinite(b)):  # NaN or a finite/non-finite mismatch
                    bad.append((o['seed_i'], r['arm'], r['x'], k, 'non-finite')); continue
                d = abs(a - b) / max(abs(b), 1e-300)
                mx = max(mx, d)
                if d > REL_TOL:
                    bad.append((o['seed_i'], r['arm'], r['x'], k))
            for k, kq in G0_T:
                if r[k] != _tval(q[kq]):
                    bad.append((o['seed_i'], r['arm'], r['x'], k))
            for k, kq in G0_T1:
                if not (_fval(r.get(k)) == _fval(q.get(kq))):          # NaN never equal
                    bad.append((o['seed_i'], r['arm'], r['x'], k, 'stage-1 threshold'))
    seeds_ok = sorted(o['seed_i'] for o in per_seed) == CLOSURE_SEEDS
    n = sum(len(o['rows']) for o in per_seed)
    ok = seeds_ok and not bad and n == len(CLOSURE_SEEDS) * len(ARMS) * len(X_GRID)
    return ok, dict(n_rows=n, seeds_ok=seeds_ok, n_mismatches=len(bad), mismatches=bad[:20],
                    max_rel_deviation=mx)


def g1_check(per_seed):
    rows = [r for o in per_seed for r in o['rows']]
    eps_ok = all(r[f'eps1_{ek(e)}'] >= e for r in rows for e in EPS_IN)
    ord_ok = all(r[f'ffit_{ek(a)}'] >= r[f'ffit_{ek(b)}'] for r in rows
                 for a, b in zip(EPS_IN[:-1], EPS_IN[1:]))
    scan_devs = [r['scanw_dev'] for r in rows]
    scan_dev = max(scan_devs)
    scan_ok = (all(np.isfinite(v) for v in scan_devs) and scan_dev <= 1e-12
               and all(r['scanw_same_t'] for r in rows))
    ells = [r[f'ell_{ek(e)}'] for r in rows for e in EPS_IN] + [r[f'ellho_{ek(e)}'] for r in rows for e in EPS_HO]
    ell_ok = all(0.0 <= v <= 1.0 for v in ells)
    bound_dev, bound_finite = 0.0, True
    for r in rows:
        for e, suf in [(e, '') for e in EPS_IN] + [(e, 'ho') for e in EPS_HO]:
            ell = r[f'ell{suf}_{ek(e)}']
            if ell < 1.0:
                bound = r['ul_full'] / (1.0 - ell)
                dv = (r[f'ul2s{suf}_{ek(e)}'] - bound) / bound
                if not np.isfinite(dv):
                    bound_finite = False
                else:
                    bound_dev = max(bound_dev, dv)
    bound_ok = bound_finite and bound_dev <= REL_TOL
    cal_ok = all(r[f't1ho_in_cal_{ek(e)}'] for r in rows for e in EPS_HO)
    seeds_ok = sorted(o['seed_i'] for o in per_seed) == SEEDS
    cal_seeds = sorted(o['cal_seed_j'] for o in per_seed)
    disjoint_ok = cal_seeds == CAL_SEEDS and not (set(cal_seeds) & set(SEEDS)) and \
        not (set(SEEDS + cal_seeds) & set(CLOSURE_SEEDS + list(R35.SEEDS)))
    ok = eps_ok and ord_ok and scan_ok and ell_ok and bound_ok and cal_ok and seeds_ok and disjoint_ok
    return ok, dict(eps1_meets_target=eps_ok, ffit_ordered=ord_ok, scanw_max_rel_dev=scan_dev,
                    scanw_ok=scan_ok, ell_in_range=ell_ok, max_bound_excess=bound_dev, bound_finite=bound_finite,
                    bound_ok=bound_ok,
                    heldout_threshold_from_calibration=cal_ok, seeds_ok=seeds_ok, seeds_disjoint=disjoint_ok)


def g2_check(per_seed):
    n = len(per_seed)
    fr = {}
    for arm in ARMS:
        for x in X_GRID:
            rs = [r for o in per_seed for r in o['rows'] if r['arm'] == arm and r['x'] == x]
            for e, suf in [(e, '') for e in EPS_IN] + [(e, 'ho') for e in EPS_HO]:
                k = ek(e)
                bad = sum(1 for r in rs if r[f't2s{suf}_{k}'] == T_MAX and r[f'B2s{suf}_{k}'] > 0)
                fr[f'{arm},{x},2s{suf}_{k}'] = bad / n
    worst = max(fr.values())
    return worst <= CEIL_FRAC, dict(worst_fraction=worst, limit=CEIL_FRAC, t_max=T_MAX, fractions=fr)


# ── Aggregation, predictions, verdict ──
def _ms(v):
    v = np.asarray(v, float)
    if not np.all(np.isfinite(v)):
        return float('nan'), float('nan')
    return float(v.mean()), float(v.std(ddof=1))


def aggregate(per_seed):
    agg = {}
    for arm in ARMS:
        for x in X_GRID:
            rs = [r for o in per_seed for r in o['rows'] if r['arm'] == arm and r['x'] == x]
            a = {}
            for e, suf in [(e, '') for e in EPS_IN] + [(e, 'ho') for e in EPS_HO]:
                k = ek(e)
                for name, vals in ((f'ffit{suf}_{k}', [r[f'ffit{suf}_{k}'] for r in rs]),
                                   (f'rho{suf}_{k}', [r[f'ul2s{suf}_{k}'] / r['ul_full'] for r in rs]),
                                   (f'ell{suf}_{k}', [r[f'ell{suf}_{k}'] for r in rs]),
                                   (f't1{suf}_{k}', [r[f't1{suf}_{k}'] for r in rs]),
                                   (f'eps1{suf}_{k}', [r[f'eps1{suf}_{k}'] for r in rs])):
                    a[name], a[name + '_sd'] = _ms(vals)
                lw = sum(r[f'lost_w{suf}_{k}'] for r in rs)
                rw = sum(r[f'rem_w{suf}_{k}'] for r in rs)
                a[f'inband_lost{suf}_{k}'] = sum(r[f'lostin_w{suf}_{k}'] for r in rs) / lw if lw > 0 else float('nan')
                a[f'inband_removed{suf}_{k}'] = sum(r[f'remin_w{suf}_{k}'] for r in rs) / rw if rw > 0 else float('nan')
                a[f'breakeven_ratio{suf}_{k}'] = 1.0 - a[f'ffit{suf}_{k}']
            for e in EPS_HO:
                k = ek(e)
                a[f'drho_ho_{k}'], a[f'drho_ho_{k}_sd'] = _ms([(r[f'ul2sho_{k}'] - r[f'ul2s_{k}']) / r['ul_full'] for r in rs])
            a['R_UL'], a['R_UL_sd'] = _ms([r['ul_pos'] / r['ul_full'] for r in rs])
            agg[f'arm={arm},x={x}'] = a
    return agg


def _r(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 10)


SCAN = ('0.970', '0.965', '0.960', '0.955', '0.950')
PRED_SPEC = [
    # id, tier, description, criterion, source, comparison, limit
    ('C1', 'Core', 'The cost rises monotonically across the fine scan (M, x = 0)',
     'mean rho(0.97) < rho(0.965) < rho(0.96) < rho(0.955) < rho(0.95)', ('order_up', 'rho_'), 'order', None),
    ('C2', 'Core', 'A 3.5% budget still costs under 0.5% (M, x = 0)',
     'mean rho(0.965) < 1.005', ('M', 0, 'rho_0.965'), '<', C2_LIMIT),
    ('C3', 'Core', 'With a held-out threshold, the 3% budget costs under 1% (M, x = 0)',
     'mean rho_ho(0.97) < 1.01', ('M', 0, 'rhoho_0.970'), '<', C3_LIMIT),
    ('C4', 'Core', 'Mean achieved signal retention is at least 96.5% at the 3% budget, held-out threshold (M, x = 0)',
     'mean eps1_ho(0.97) >= 0.965', ('M', 0, 'eps1ho_0.970'), '>=', C4_LIMIT),
    ('S1', 'Secondary', 'The in-band share of lost signal falls monotonically (M, x = 0)',
     'pooled share(0.97) > share(0.965) > share(0.96) > share(0.955) > share(0.95)', ('order_down', 'inband_lost_'), 'order', None),
    ('S2', 'Secondary', 'Most lost signal still lies inside a band at a 4% budget (M, x = 0)',
     'pooled in-band share of lost signal, eps* = 0.96, > 0.5', ('M', 0, 'inband_lost_0.960'), '>', S2_LIMIT),
    ('S3', 'Secondary', 'Most lost signal lies outside the bands at 5% (v3.6 S4 refutation replicates) (M, x = 0)',
     'pooled in-band share of lost signal, eps* = 0.95, < 0.5', ('M', 0, 'inband_lost_0.950'), '<', S3_LIMIT),
    ('S4', 'Secondary', 'The 5% budget again costs more than 1% (M, x = 0)',
     'mean rho(0.95) > 1.01', ('M', 0, 'rho_0.950'), '>', S4_LIMIT),
    ('S5', 'Secondary', 'With a held-out threshold, the 3% budget sends under 30% to the full fit (M, x = 0)',
     'mean f_fit_ho(0.97) < 0.30', ('M', 0, 'ffitho_0.970'), '<', S5_LIMIT),
    ('S6', 'Secondary', 'Held-out and in-sample costs agree at the 3% budget (M, x = 0)',
     '|mean (UL_2s,ho - UL_2s) / UL_full at eps* = 0.97| < 0.002', ('M', 0, 'drho_ho_0.970'), 'abs<', S6_LIMIT),
    ('D1', 'Diagnostic', 'The cost at a 4% budget falls under the overlay (M)',
     'mean rho(0.96, x = 400) < mean rho(0.96, x = 0)', None, 'overlay', None),
    ('D2', 'Diagnostic', 'Mean achieved signal retention deviates from every held-out target by less than 0.5 pp (M, x = 0)',
     'max over eps* of |mean eps1_ho - eps*| < 0.005', None, 'calib', None),
]


def evaluate_predictions(agg, gates_ok, g2_ok):
    out = []
    for pid, tier, desc, crit, src, cmp, lim in PRED_SPEC:
        p = dict(id=pid, tier=tier, description=desc, criterion=crit)
        if not gates_ok:
            p.update(value=None, status='NOT EVALUATED'); out.append(p); continue
        if not g2_ok:
            p.update(value=None, status='NOT EVALUABLE'); out.append(p); continue
        A = lambda arm, x, k: _r(agg[f'arm={arm},x={x}'][k])
        if cmp == 'order':
            v = [A('M', 0, src[1] + k) for k in SCAN]
            if any(t is None for t in v):
                p.update(value=None, status='NOT EVALUABLE')
            else:
                up = all(a < b for a, b in zip(v[:-1], v[1:]))
                down = all(a > b for a, b in zip(v[:-1], v[1:]))
                p.update(value=v, status='CONFIRMED' if (up if src[0] == 'order_up' else down) else 'REFUTED')
        elif cmp == 'overlay':
            v = [A('M', 400, 'rho_0.960'), A('M', 0, 'rho_0.960')]
            if any(t is None for t in v):
                p.update(value=None, status='NOT EVALUABLE')
            else:
                p.update(value=v, status='CONFIRMED' if v[0] < v[1] else 'REFUTED')
        elif cmp == 'calib':
            v = [A('M', 0, f'eps1ho_{ek(e)}') for e in EPS_HO]
            if any(t is None for t in v):
                p.update(value=None, status='NOT EVALUABLE')
            else:
                dev = max(abs(a - e) for a, e in zip(v, EPS_HO))
                p.update(value=round(dev, 10), status='CONFIRMED' if dev < D2_LIMIT else 'REFUTED')
        else:
            v = A(*src)
            if v is None:
                p.update(value=None, status='NOT EVALUABLE')
            else:
                ok = {'<': v < lim, '>': v > lim, '>=': v >= lim, 'abs<': abs(v) < lim}[cmp]
                p.update(value=v, status='CONFIRMED' if ok else 'REFUTED')
        out.append(p)
    return out


def overall_verdict(gates, preds):
    if not (gates['g0_passed'] and gates['g1_passed']):
        return 'NOT EVALUATED (code failure)'
    if not gates['g2_passed']:
        return 'INDETERMINATE (ceiling)'
    st = {p['id']: p['status'] for p in preds}
    core = [st[c] for c in ('C1', 'C2', 'C3', 'C4')]
    if any(s != 'CONFIRMED' and s != 'REFUTED' for s in core):
        return 'INDETERMINATE'
    if all(s == 'CONFIRMED' for s in core):
        return 'SUPPORTED'
    if st['C2'] == 'REFUTED' and st['C3'] == 'REFUTED':
        return 'NOT SUPPORTED'
    return 'PARTIAL'


# ── Output ──
def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


_P = ('ffit', 'ul2s', 't2s', 'B2s', 'S2s', 'lost_w', 'lostin_w', 'rem_w', 'remin_w', 'ell')
ROW_KEYS = (['seed_i', 'cal_seed_j', 'arm', 'x', 'ul_full', 't_full', 'B_full', 'S_full', 'ul_pos', 't_pos',
             'B_pos', 'S_pos', 'scanw_dev', 'scanw_same_t', 'K_w'] +
            [f'{p}_{ek(e)}' for e in EPS_IN for p in ('t1', 'eps1') + _P] +
            [f'{p}_{ek(e)}' for e in EPS_HO for p in ('t1ho', 'eps1cal', 't1ho_in_cal', 'eps1ho') +
             tuple(q + 'ho' for q in _P)])


def write_outputs(per_seed, agg, preds, verdict, gates, runtime_s):
    with open(os.path.join(_DIR, 'v37_prereg_per_seed.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(ROW_KEYS)
        for o in per_seed:
            for r in o['rows']:
                wr.writerow(['' if r.get(k) is None else r.get(k) for k in ROW_KEYS])
    with open(os.path.join(_DIR, 'v37_prereg_prediction_scorecard.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['ID', 'Tier', 'Description', 'Criterion', 'Value', 'Status'])
        for gid, key, desc in (('G0', 'g0_passed', 'Reproduction of the published v3.6 per-seed rows (seeds 100-149)'),
                               ('G1', 'g1_passed', 'Structural checks (seeds 150-199, calibration 200-249)'),
                               ('G2', 'g2_passed', 'Ceiling criterion for the two-stage optima')):
            wr.writerow([gid, 'Gate', desc, '', '', 'PASS' if gates[key] else 'FAIL'])
        for p in preds:
            wr.writerow([p['id'], p['tier'], p['description'], p['criterion'], p['value'], p['status']])
        wr.writerow(['OVERALL', '', 'Overall verdict', '', '', verdict])
    out = dict(config=dict(seeds=[SEEDS[0], SEEDS[-1]], calibration_seeds=[CAL_SEEDS[0], CAL_SEEDS[-1]],
                           closure_seeds=[CLOSURE_SEEDS[0], CLOSURE_SEEDS[-1]], x_grid=X_GRID, arms=list(ARMS),
                           eps_in_sample=list(EPS_IN), eps_held_out=list(EPS_HO), t_max=T_MAX,
                           ceil_frac=CEIL_FRAC, prereg_doi='10.5281/zenodo.24975644',
                           predecessor_doi='10.5281/zenodo.24964324'),
               gates=gates, aggregate=agg, predictions=preds, overall_verdict=verdict,
               per_seed=per_seed, runtime_s=runtime_s)
    with open(os.path.join(_DIR, 'v37_prereg_results.json'), 'w') as f:
        json.dump(_clean(out), f, indent=1)


def _pool():
    return Pool(min(os.cpu_count() or 1, 8))


def closure():
    t0 = time.time()
    with _pool() as p:
        per_seed = p.map(_closure, CLOSURE_SEEDS)
    ok, d = g0_check(per_seed)
    out = dict(g0_passed=ok, g0=d, runtime_s=round(time.time() - t0, 1),
               note=('Closure mode: seeds 100-149, published v3.6 quantities only (full tag, lambda_pos, '
                     'in-sample two-stage and lost-signal location at eps* = 0.98, 0.97, 0.95). No v3.7 '
                     'quantity (eps* = 0.965, 0.96, 0.955, held-out thresholds) was computed, and no seed '
                     '150-249 was touched.'))
    with open(os.path.join(_DIR, 'v37_prefreeze_closure.json'), 'w') as f:
        json.dump(_clean(out), f, indent=1)
    print(f"G0 ({d['n_rows']} rows): {'PASS' if ok else 'FAIL'}; mismatches {d['n_mismatches']}; "
          f"max rel dev {d['max_rel_deviation']:.1e}; {out['runtime_s']} s", flush=True)
    if not ok:
        fail = dict(g0_passed=False, g0=d, runtime_s=out['runtime_s'], mode='closure',
                    note='G0 failed in closure mode; no seed 150-249 was touched.')
        with open(os.path.join(_DIR, 'v37_g0_failure.json'), 'w') as f:
            json.dump(_clean(fail), f, indent=1)
        sys.exit(2)


def smoke():
    """Code-path test on pre-freeze seed i = 0 with calibration seed 1 (not registered).
    Pass/fail only; no metric is printed or written."""
    o = run_seed(0, cal_offset=1)
    rows = o['rows']
    need = set(ROW_KEYS) - {'seed_i', 'cal_seed_j'}
    ok = (len(rows) == len(ARMS) * len(X_GRID) and all(need <= set(r) for r in rows)
          and all(np.isfinite(r['ul_full']) for r in rows)
          and all(r[f't1ho_in_cal_{ek(e)}'] for r in rows for e in EPS_HO))
    print(f"Smoke test (seed i=0, calibration seed 1, {len(ARMS)} arms x {len(X_GRID)} x, {o['time_s']} s): "
          f"{'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


def abort_on_g0(d0, runtime_s):
    """G0 failed: record the details, do not touch seeds 150-249, exit with a failure code."""
    out = dict(g0_passed=False, g0=d0, runtime_s=runtime_s, overall_verdict='NOT EVALUATED (code failure)',
               note='G0 failed; the registered run was stopped before any evaluation or calibration seed was run.')
    with open(os.path.join(_DIR, 'v37_g0_failure.json'), 'w') as f:
        json.dump(_clean(out), f, indent=1)
    print(f"G0 FAILED ({d0['n_mismatches']} mismatches, seeds_ok={d0['seeds_ok']}, rows={d0['n_rows']}); "
          f"details in v37_g0_failure.json. Seeds 150-249 not run. Overall verdict: NOT EVALUATED (code failure)",
          flush=True)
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
    with _pool() as p:
        clo = p.map(_closure, CLOSURE_SEEDS)
    ok0, d0 = g0_check(clo)
    print(f"G0: {'PASS' if ok0 else 'FAIL'}", flush=True)
    if not ok0:
        abort_on_g0(d0, round(time.time() - t0, 1))
    with _pool() as p:
        per_seed = p.map(_registered, SEEDS)
    ok1, d1 = g1_check(per_seed)
    ok2, d2 = g2_check(per_seed)
    gates = dict(g0_passed=ok0, g0=d0, g1_passed=ok1, g1=d1, g2_passed=ok2, g2=d2)
    agg = aggregate(per_seed) if (ok0 and ok1) else {}
    preds = evaluate_predictions(agg, ok0 and ok1, ok2)
    verdict = overall_verdict(gates, preds)
    write_outputs(per_seed, agg, preds, verdict, gates, round(time.time() - t0, 1))
    print(f"G0: {'PASS' if ok0 else 'FAIL'}   G1: {'PASS' if ok1 else 'FAIL'}   "
          f"G2: {'PASS' if ok2 else 'FAIL'} (worst fraction {d2['worst_fraction']:.2f})")
    print(f"Done in {time.time() - t0:.1f} s. Overall verdict: {verdict}")


if __name__ == '__main__':
    main()
