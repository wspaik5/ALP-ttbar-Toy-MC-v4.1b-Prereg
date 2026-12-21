#!/usr/bin/env python3
"""v3.5 Pre-Registration: Combined and Two-Stage Discriminators with the Measured Fit Term.

Tests two uses of the position channel lambda_pos together with the full tag lambda
(v3.4 post-registration, Section 8.1, second new direction, and v3.1 Section 7.12):

  combined   accept a vertex if lambda >= t_f AND lambda_pos >= t_p (a vertex flagged by
             either channel is rejected); (t_f, t_p) scanned on the v3.4 grid
  two-stage  stage 1: lambda_pos >= t1, with t1 set on the base signal so that a fraction
             eps* of it passes (eps* = 0.99, 0.95, 0.90); stage 2: the full tag
             lambda >= t_f on stage-1 survivors only, t_f scanned on the v3.4 grid.
             The fraction of base conversions passing stage 1, f_fit, is a toy proxy for
             the number of full vertex fits required (cost); it is not a CPU time.

Both use the conversion trimming of the full tag (rem_full), so that the comparison with
the full tag isolates the selection. Arms T, M, M0 and seeds i = 50-99 as in v3.4.
No quantity specific to v3.5 (combined or two-stage) has been computed on any registered
seed before the freeze; the predictions were derived from the published v3.4 results and
from an analytic calculation with the frozen tag formula (analytic_expectations_v35.py).

Gates:
  G0  reproduction: this code path reproduces the published v3.4 per-seed rows
      (ul_full, ul_pos, t_full, t_pos, B, S) for every arm, seed and x
  G1  structure: the t_p = None slice of the combined scan equals the full tag in UL proxy
      (relative 1e-9; the selected threshold may differ only at a numerical tie); the achieved
      stage-1 efficiency is >= eps* in every row; f_fit is ordered in eps*
  G2  ceiling: a best cut at lambda = 100 with B > 0 in at most 5% of seeds, for every
      combined (t_f or t_p) and two-stage (t_f) optimum, each arm and x

Frozen modules: endcap_sim.py, mtag_v24.py, mtag_v22.py (MD5 verified)
Unchanged modules: run_v34_prereg.py, run_v33_prereg.py, fitterm_v33.py,
run_v32_prereg.py, pileup_v32.py; reference data v32_prereg_per_seed.csv,
v34_prereg_per_seed.csv (MD5 verified)

Usage:
  python run_v35_prereg.py            # full pre-registered run (after DOI freeze)
  python run_v35_prereg.py --closure  # G0 only: full tag and lambda_pos rows vs v3.4
  python run_v35_prereg.py --smoke    # code-path test on pre-freeze seed i = 0; pass/fail only

Pre-registration DOI: 10.5281/zenodo.24857386
Predecessor: 10.5281/zenodo.24827079 (v3.4 post-registration)
"""

import os, sys, json, csv, time, hashlib, argparse
import numpy as np
from multiprocessing import Pool

_DIR = os.path.dirname(os.path.abspath(__file__))
EXPECTED_MD5 = {
    'run_v34_prereg.py':       '51e2c30b8e1def3406c2d1864024d42a',
    'v34_prereg_per_seed.csv': 'bde41591685eeb83ae2201b8327fd635',
}
for fname, expected in EXPECTED_MD5.items():
    actual = hashlib.md5(open(os.path.join(_DIR, fname), 'rb').read()).hexdigest()
    if actual != expected:
        sys.exit(f"FATAL: MD5 mismatch for {fname} ({actual} != {expected}).")

sys.path.insert(0, _DIR)
import run_v34_prereg as R34          # verifies v3.3, v3.2 and frozen modules
from run_v34_prereg import R33, v32, pu
import fitterm_v33 as ft
import mtag_v24
print("v3.4 module and reference data verified (MD5).")

# ── Pre-registered parameters ──
SEEDS = list(R34.SEEDS)                            # i = 50-99
X_GRID = list(R34.X_GRID)                          # [0, 25, 50, 100, 200, 400]
ARMS = ('T', 'M', 'M0')
GRID = R34.V34_GRID                                # None, -4..80 step 1, 82..100 step 2
TNUM = np.array([-np.inf if t is None else t for t in GRID])
T_MAX = 100.0
CEIL_FRAC = 0.05
REL_TOL = 1e-9
EPS_TARGETS = (0.99, 0.95, 0.90)
C1_LIMIT = 0.01        # combined gain at x = 0 (one-sided upper)
C2_LIMIT = 0.25        # f_fit at eps* = 0.95, x = 0
C3_LIMIT = 1.01        # UL_2s(0.95) / UL_full at x = 0
S1_LIMIT = 0.50        # f_fit at eps* = 0.99, x = 0
S3_LIMIT = 1.02        # UL_2s(0.95) / UL_full at x = 200
D2_LIMIT = 0.01        # combined gain at x = 200


# ── Tag arrays (the v3.4 evaluation, up to the selection scan) ──
def tag_arrays(arm, ctx, x):
    """Samples, lambda, lambda_pos and the trimmed conversion indices for one (arm, x).
    Arm T follows v32.evaluate_config; arms M and M0 follow R33.evaluate_arm."""
    conv = pu.apply_position(ctx['conv'], x, 1.0, ctx['uz_c'])
    sig = pu.apply_position(ctx['sig'], x, 1.0, ctx['uz_s'])
    if arm == 'T':
        if x == 0:
            dc, ds = ctx['dchi2_c0'], ctx['dchi2_s0']
        else:
            dc, _ = R33.endcap_sim.compute_dchi2_endcap(conv)
            ds, _ = R33.endcap_sim.compute_dchi2_endcap(sig)
        noise = True
    else:
        dc, ds = ft.dchi2_3d(conv, 'measured'), ft.dchi2_3d(sig, 'measured')
        noise = (arm == 'M')
    if noise:
        dc = pu.apply_fit_noise(dc, x, 1.0, ctx['tau0'], ctx['uc_c'])
        ds = pu.apply_fit_noise(ds, x, 1.0, ctx['tau0'], ctx['uc_s'])
    lam_c = mtag_v24.lam(conv['zm'], conv['sz'], dc)
    lam_s = mtag_v24.lam(sig['zm'], sig['sz'], ds)
    lp_c = v32.compute_lam_pos(conv['zm'], conv['sz'])
    lp_s = v32.compute_lam_pos(sig['zm'], sig['sz'])
    rem_full, _, _ = v32.apply_trim(lam_c, conv['base'])
    rem_pos, _, _ = v32.apply_trim(lp_c, conv['base'])
    return conv, sig, lam_c, lam_s, lp_c, lp_s, rem_full, rem_pos


def trimmed(sample, removed, extra_mask=None):
    d = dict(sample)
    b = sample['base'].copy()
    b[removed] = False
    if extra_mask is not None:
        b &= extra_mask
    d['base'] = b
    return d


def scan1(sig, bkg, lam_s, lam_c):
    """Best toy UL proxy on the v3.4 grid (R34.table_scan); clears its side capture."""
    r = R34.table_scan(sig, bkg, lam_s, lam_c)
    R34._CAPTURE.clear()
    return r


def windows(sig, bkg):
    """Registered mass-window candidates, same order as v32.scan_with_window."""
    m = v32.M_ALP
    c = [(np.ones(len(sig['z']), bool), np.ones(len(bkg['z']), bool))]
    for lo in np.linspace(0, 1.5 * m, 31):
        for hi in (3 * m + 0.01, np.inf):
            c.append(((sig['m'] > lo) & (sig['m'] < hi), (bkg['m'] > lo) & (bkg['m'] < hi)))
    return c


def _kidx(lam):
    """Index of the largest grid threshold <= lam (0 = no threshold)."""
    l = np.where(np.isfinite(lam), lam, -np.inf)
    return np.searchsorted(TNUM, l, side='right') - 1


def scan2(sig, bkg, lf_s, lf_c, lp_s, lp_c):
    """Combined scan: accept lambda >= t_f AND lambda_pos >= t_p, (t_f, t_p) on the v3.4
    grid, minimised over the registered mass windows. Ties: first window, then first
    (t_f, t_p) in grid order with t_f outer. Also returns the t_p = None slice optimum."""
    n = len(GRID)
    kfs, kfc, kps, kpc = _kidx(lf_s), _kidx(lf_c), _kidx(lp_s), _kidx(lp_c)
    L = np.full((n, n), np.inf); SS = np.zeros((n, n)); BB = np.zeros((n, n))
    for ms, mb in windows(sig, bkg):
        cnt = []
        for kf, kp, w, mask in ((kfs, kps, sig['w'], sig['base'] & ms),
                                (kfc, kpc, bkg['w'], bkg['base'] & mb)):
            h = np.bincount(kf[mask] * n + kp[mask], weights=w[mask], minlength=n * n)
            h = h.reshape(n, n)
            cnt.append(h[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1])
        S, B = cnt
        nup = np.maximum(3.0, 2.0 * np.sqrt(np.maximum(B, 0.0)))
        with np.errstate(divide='ignore'):
            lim = np.where(S > 0, nup / np.where(S > 0, S, 1.0), np.inf)
        better = lim < L
        L = np.where(better, lim, L); SS = np.where(better, S, SS); BB = np.where(better, B, BB)
    k = int(np.argmin(L))
    a, b = divmod(k, n)
    a0 = int(np.argmin(L[:, 0]))
    return dict(limit=float(L[a, b]), t_f=GRID[a], t_p=GRID[b], S=float(SS[a, b]),
                B=float(BB[a, b]), slice_limit=float(L[a0, 0]), slice_t=GRID[a0])


def stage1_threshold(lp_s, w, base, eps):
    """Largest t such that the weighted fraction of base signal with lambda_pos >= t is
    at least eps; t is a lambda_pos value of the base signal. Returns (t1, eps1).
    With equal weights (the toy signal) the rule is evaluated in integers: at least
    ceil(eps * n) of the n base signal vertices must pass, eps given to 1e-3. eps1 can
    exceed eps because the sample is discrete and because of ties in lambda_pos."""
    l, ww = lp_s[base], w[base]
    o = np.argsort(l, kind='stable')
    l, ww = l[o], ww[o]
    n = len(l)
    equal = bool(np.all(ww == ww[0]))
    if equal:
        k = int(round(eps * 1000))
        need = -((-k * n) // 1000)                   # ceil(eps * n), exact
        i = n - need
    else:
        tail = np.cumsum(ww[::-1])[::-1] / ww.sum()
        i = int(np.where(tail >= eps * (1 - 1e-12))[0].max())
    t1 = float(l[i])
    j = int(np.searchsorted(l, t1, side='left'))      # first occurrence (ties)
    eps1 = (n - j) / n if equal else float(ww[j:].sum() / ww.sum())
    return t1, eps1


def eval_row(arm, ctx, x, full=True):
    conv, sig, lam_c, lam_s, lp_c, lp_s, rem_full, rem_pos = tag_arrays(arm, ctx, x)
    tf = trimmed(conv, rem_full)
    sf = scan1(sig, tf, lam_s, lam_c)
    sp = scan1(sig, trimmed(conv, rem_pos), lp_s, lp_c)
    row = dict(arm=arm, x=x, ul_full=sf['limit'], t_full=sf['t'], B_full=sf['B'], S_full=sf['S'],
               ul_pos=sp['limit'], t_pos=sp['t'], B_pos=sp['B'], S_pos=sp['S'])
    if not full:
        return row
    c = scan2(sig, tf, lam_s, lam_c, lp_s, lp_c)
    row.update(ul_comb=c['limit'], t_comb_f=c['t_f'], t_comb_p=c['t_p'], B_comb=c['B'],
               S_comb=c['S'], comb_slice_dev=abs(c['slice_limit'] - sf['limit']) / sf['limit'],
               comb_slice_same_t=(c['slice_t'] == sf['t']))
    nb = int(conv['base'].sum())
    for e in EPS_TARGETS:
        t1, e1 = stage1_threshold(lp_s, sig['w'], sig['base'], e)
        ffit = float((conv['base'] & (lp_c >= t1)).sum()) / nb
        s2 = scan1(trimmed(sig, np.array([], int), lp_s >= t1), trimmed(conv, rem_full, lp_c >= t1),
                   lam_s, lam_c)
        k = f'{e:.2f}'
        row.update({f't1_{k}': t1, f'eps1_{k}': e1, f'ffit_{k}': ffit, f'ul2s_{k}': s2['limit'],
                    f't2s_{k}': s2['t'], f'B2s_{k}': s2['B'], f'S2s_{k}': s2['S']})
    return row


def run_seed(i, full=True):
    t0 = time.time()
    ctx = R33.make_context(i)
    rows = [eval_row(arm, ctx, x, full) for arm in ARMS for x in X_GRID]
    for r in rows:
        r['seed_i'] = i
    return dict(seed_i=i, rows=rows, time_s=round(time.time() - t0, 1))


def _full(i):
    return run_seed(i, True)


def _closure(i):
    return run_seed(i, False)


# ── Gates ──
def load_v34():
    ref = {}
    with open(os.path.join(_DIR, 'v34_prereg_per_seed.csv')) as f:
        for r in csv.DictReader(f):
            ref[(int(r['seed_i']), r['arm'], int(r['x']))] = r
    return ref


def g0_check(per_seed):
    ref = load_v34()
    bad, mx = [], 0.0
    for o in per_seed:
        for r in o['rows']:
            q = ref.get((o['seed_i'], r['arm'], r['x']))
            if q is None:
                bad.append((o['seed_i'], r['arm'], r['x'], 'missing')); continue
            for k in ('ul_full', 'ul_pos', 'B_full', 'S_full', 'B_pos', 'S_pos'):
                a, b = float(r[k]), float(q[k])
                d = abs(a - b) / abs(b) if b != 0 else abs(a)
                mx = max(mx, d)
                if d > REL_TOL:
                    bad.append((o['seed_i'], r['arm'], r['x'], k))
            for k in ('t_full', 't_pos'):
                a = r[k]; b = None if q[k] == '' else float(q[k])
                if a != b:
                    bad.append((o['seed_i'], r['arm'], r['x'], k))
    seeds_ok = sorted(o['seed_i'] for o in per_seed) == SEEDS
    return (seeds_ok and not bad), dict(n_rows=sum(len(o['rows']) for o in per_seed),
                                        seeds_ok=seeds_ok, n_mismatches=len(bad),
                                        mismatches=bad[:20], max_rel_deviation=mx)


def g1_check(per_seed):
    rows = [r for o in per_seed for r in o['rows']]
    dev = max(r['comb_slice_dev'] for r in rows)
    n_diff_t = sum(1 for r in rows if not r['comb_slice_same_t'])   # numerical ties; recorded only
    eps_ok = all(r[f'eps1_{e:.2f}'] >= e for r in rows for e in EPS_TARGETS)
    ord_ok = all(r['ffit_0.90'] <= r['ffit_0.95'] <= r['ffit_0.99'] for r in rows)
    comb_le = all(r['ul_comb'] <= r['ul_full'] * (1 + 1e-12) for r in rows)
    ok = dev <= REL_TOL and eps_ok and ord_ok and comb_le
    return ok, dict(max_slice_rel_deviation=dev, slice_rows_with_other_tied_threshold=n_diff_t,
                    eps1_meets_target=eps_ok, ffit_ordered=ord_ok, comb_not_above_full=comb_le)


def g2_check(per_seed):
    worst, table = 0.0, {}
    n = len(per_seed)
    for arm in ARMS:
        for x in X_GRID:
            rs = [r for o in per_seed for r in o['rows'] if r['arm'] == arm and r['x'] == x]
            f = sum(1 for r in rs if (r['t_comb_f'] == T_MAX or r['t_comb_p'] == T_MAX)
                    and r['B_comb'] > 0) / n
            table[f"{arm},{x},comb"] = f; worst = max(worst, f)
            for e in EPS_TARGETS:
                k = f'{e:.2f}'
                f = sum(1 for r in rs if r[f't2s_{k}'] == T_MAX and r[f'B2s_{k}'] > 0) / n
                table[f"{arm},{x},2s_{k}"] = f; worst = max(worst, f)
    return worst <= CEIL_FRAC, dict(worst_fraction=worst, limit=CEIL_FRAC, t_max=T_MAX,
                                    fractions=table)


# ── Aggregation and predictions ──
def _ms(v):
    v = np.asarray(v, float)
    if len(v) == 0 or not np.all(np.isfinite(v)):
        return float('nan'), float('nan')
    return float(v.mean()), float(v.std(ddof=1))


def aggregate(per_seed):
    agg = {}
    for o in per_seed:
        R = {(r['arm'], r['x']): r for r in o['rows']}
        for (arm, x), r in R.items():
            a = agg.setdefault((arm, x), {})
            a.setdefault('gain_comb', []).append(r['ul_full'] / r['ul_comb'] - 1.0)
            a.setdefault('gain_comb_TminusArm', []).append(
                (R[('T', x)]['ul_full'] / R[('T', x)]['ul_comb']) - (r['ul_full'] / r['ul_comb']))
            a.setdefault('R_UL', []).append(r['ul_pos'] / r['ul_full'])
            for e in EPS_TARGETS:
                k = f'{e:.2f}'
                a.setdefault(f'ffit_{k}', []).append(r[f'ffit_{k}'])
                a.setdefault(f'eps1_{k}', []).append(r[f'eps1_{k}'])
                a.setdefault(f't1_{k}', []).append(r[f't1_{k}'])
                a.setdefault(f'rho2s_{k}', []).append(r[f'ul2s_{k}'] / r['ul_full'])
                a.setdefault(f'pos_over_2s_{k}', []).append(r['ul_pos'] / r[f'ul2s_{k}'])
                a.setdefault(f'ffit_step_{k}', []).append(
                    r[f'ffit_{k}'] - R[(arm, 0)][f'ffit_{k}'])
    out = {}
    for key, d in agg.items():
        out[key] = {}
        for name, v in d.items():
            out[key][name], out[key][name + '_sd'] = _ms(v)
    return out


def _r(v):
    return round(v, 10)


def evaluate_predictions(agg, gates_ok, g2_ok):
    v = lambda arm, x, key: agg.get((arm, x), {}).get(key, float('nan'))

    def crit(fn, *vals):
        return None if not all(np.isfinite(x) for x in vals) else bool(fn(*vals))

    specs = [
        ('C1', 'Core', 'Combined discriminator adds little to the full tag (M, x = 0)',
         'mean[UL_full / UL_comb] - 1 < 0.01',
         lambda: crit(lambda a: _r(a) < C1_LIMIT, v('M', 0, 'gain_comb'))),
        ('C2', 'Core', 'A 5% stage-1 signal-loss budget removes most full fits (M, x = 0)',
         'mean f_fit(eps* = 0.95) < 0.25',
         lambda: crit(lambda a: _r(a) < C2_LIMIT, v('M', 0, 'ffit_0.95'))),
        ('C3', 'Core', 'The two-stage scheme costs little sensitivity (M, x = 0)',
         'mean[UL_2s(0.95) / UL_full] < 1.01',
         lambda: crit(lambda a: _r(a) < C3_LIMIT, v('M', 0, 'rho2s_0.95'))),
        ('C4', 'Core', 'The two-stage scheme beats lambda_pos alone under the overlay (M, x = 200)',
         'mean[UL_pos / UL_2s(0.95)] > 1',
         lambda: crit(lambda a: _r(a) > 1.0, v('M', 200, 'pos_over_2s_0.95'))),
        ('S1', 'Secondary', 'A 1% stage-1 signal-loss budget saves less than half the fits (M, x = 0)',
         'mean f_fit(eps* = 0.99) > 0.5',
         lambda: crit(lambda a: _r(a) > S1_LIMIT, v('M', 0, 'ffit_0.99'))),
        ('S2', 'Secondary', 'The cost proxy rises with the overlay (M)',
         'mean[f_fit(0.95, x = 400) - f_fit(0.95, x = 0)] > 0',
         lambda: crit(lambda a: _r(a) > 0.0, v('M', 400, 'ffit_step_0.95'))),
        ('S3', 'Secondary', 'The two-stage sensitivity cost stays small under the overlay (M, x = 200)',
         'mean[UL_2s(0.95) / UL_full] < 1.02',
         lambda: crit(lambda a: _r(a) < S3_LIMIT, v('M', 200, 'rho2s_0.95'))),
        ('S4', 'Secondary', 'Results at x = 200 hold without the ad hoc fit noise (M0)',
         'M0, x = 200: mean g_comb < 0.01, mean[UL_2s(0.95)/UL_full] < 1.02, mean[UL_pos/UL_2s(0.95)] > 1',
         lambda: crit(lambda a, b, c: _r(a) < D2_LIMIT and _r(b) < S3_LIMIT and _r(c) > 1.0,
                      v('M0', 200, 'gain_comb'), v('M0', 200, 'rho2s_0.95'), v('M0', 200, 'pos_over_2s_0.95'))),
        ('D1', 'Diagnostic', 'The truth-based fit term leaves more room for the combined cut',
         'mean[gain_comb^T(0) - gain_comb^M(0)] > 0',
         lambda: crit(lambda a: _r(a) > 0.0, v('M', 0, 'gain_comb_TminusArm'))),
        ('D2', 'Diagnostic', 'Combined gain stays small under the overlay (M, x = 200)',
         'mean[UL_full / UL_comb] - 1 < 0.01',
         lambda: crit(lambda a: _r(a) < D2_LIMIT, v('M', 200, 'gain_comb'))),
    ]
    out = []
    for pid, tier, desc, criterion, fn in specs:
        if not gates_ok:
            status = 'NOT EVALUATED'
        elif not g2_ok:
            status = 'NOT EVALUABLE'
        else:
            res = fn()
            status = 'NOT EVALUABLE' if res is None else ('CONFIRMED' if res else 'REFUTED')
        out.append(dict(id=pid, tier=tier, description=desc, criterion=criterion, status=status))
    return out


def overall_verdict(gates, preds):
    if not (gates.get('g0_passed') and gates.get('g1_passed')):
        return 'NOT EVALUATED (gate failed)'
    if not gates.get('g2_passed'):
        return 'INDETERMINATE (ceiling criterion G2 failed)'
    st = {p['id']: p['status'] for p in preds}
    core = [st['C1'], st['C2'], st['C3'], st['C4']]
    if 'NOT EVALUABLE' in core:
        return 'INDETERMINATE'
    if st['C2'] == 'REFUTED' or st['C3'] == 'REFUTED':
        return 'NOT SUPPORTED'
    if all(c == 'CONFIRMED' for c in core):
        return 'SUPPORTED'
    return 'PARTIAL'


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


ROW_KEYS = (['seed_i', 'arm', 'x', 'ul_full', 't_full', 'B_full', 'S_full', 'ul_pos', 't_pos',
             'B_pos', 'S_pos', 'ul_comb', 't_comb_f', 't_comb_p', 'B_comb', 'S_comb',
             'comb_slice_dev', 'comb_slice_same_t'] +
            [f'{p}_{e:.2f}' for e in EPS_TARGETS for p in ('t1', 'eps1', 'ffit', 'ul2s', 't2s', 'B2s', 'S2s')])


def write_outputs(per_seed, agg, preds, verdict, gates, runtime_s):
    with open(os.path.join(_DIR, 'v35_prereg_per_seed.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=ROW_KEYS)
        w.writeheader()
        for o in per_seed:
            for r in o['rows']:
                w.writerow({k: ('' if r.get(k) is None or (isinstance(r.get(k), float)
                                                           and not np.isfinite(r[k])) else r.get(k))
                            for k in ROW_KEYS})
    with open(os.path.join(_DIR, 'v35_prereg_prediction_scorecard.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['ID', 'Tier', 'Description', 'Criterion', 'Status'])
        for gid, desc in (('G0', 'Reproduction of the published v3.4 per-seed rows'),
                          ('G1', 'Structural checks of the combined and two-stage scans'),
                          ('G2', 'Ceiling criterion for the combined and two-stage optima')):
            key = gid.lower() + '_passed'
            w.writerow([gid, 'Gate', desc, '', 'PASS' if gates.get(key) else
                        ('NOT RUN' if key not in gates else 'FAIL')])
        for p in preds:
            w.writerow([p['id'], p['tier'], p['description'], p['criterion'], p['status']])
        w.writerow(['OVERALL', '', 'Overall verdict', '', verdict])
    out = dict(config=dict(seeds=[SEEDS[0], SEEDS[-1]], x_grid=X_GRID, arms=list(ARMS),
                           grid=list(GRID), t_max=T_MAX, ceil_frac=CEIL_FRAC,
                           eps_targets=list(EPS_TARGETS), prereg_doi='10.5281/zenodo.24857386',
                           predecessor_doi='10.5281/zenodo.24827079'),
               gates=gates, aggregate={f"arm={k[0]},x={k[1]}": a for k, a in agg.items()},
               predictions=preds, overall_verdict=verdict, per_seed=per_seed,
               runtime_s=runtime_s)
    with open(os.path.join(_DIR, 'v35_prereg_results.json'), 'w') as f:
        json.dump(_clean(out), f, indent=1, allow_nan=False)


def closure():
    """G0 only (full tag and lambda_pos; no combined or two-stage quantity is computed)."""
    t0 = time.time()
    with Pool(2) as p:
        out = p.map(_closure, SEEDS)
    ok, d = g0_check(out)
    print(f"G0 reproduction of v3.4: rows={d['n_rows']} mismatches={d['n_mismatches']} "
          f"max rel. deviation={d['max_rel_deviation']:.1e} -> {'PASS' if ok else 'FAIL'}")
    with open(os.path.join(_DIR, 'v35_prefreeze_closure.json'), 'w') as f:
        json.dump(_clean(dict(g0=dict(passed=ok, **d), runtime_s=round(time.time() - t0, 1),
                              note='Full tag and lambda_pos only. No combined or two-stage '
                                   'quantity was computed for seeds 50-99.')),
                  f, indent=1, allow_nan=False)
    return ok


def smoke():
    """Code-path test on pre-freeze seed i = 0 (not a registered seed). Pass/fail only;
    no metric is printed or written."""
    o = run_seed(0, True)
    rs = o['rows']
    checks = [len(rs) == len(ARMS) * len(X_GRID)]
    checks += [all(np.isfinite(r[k]) for k in ('ul_full', 'ul_pos', 'ul_comb')) for r in rs]
    checks += [all(np.isfinite(r[f'ul2s_{e:.2f}']) for e in EPS_TARGETS) for r in rs]
    checks.append(max(r['comb_slice_dev'] for r in rs) <= REL_TOL)
    checks.append(all(r[f'eps1_{e:.2f}'] >= e for r in rs for e in EPS_TARGETS))
    checks.append(all(r['ffit_0.90'] <= r['ffit_0.95'] <= r['ffit_0.99'] for r in rs))
    checks.append(all(r['ul_comb'] <= r['ul_full'] * (1 + 1e-12) for r in rs))
    print(f"Smoke test (seed i=0, {len(ARMS)} arms x {len(X_GRID)} x, {o['time_s']} s): "
          f"{'PASS' if all(checks) else 'FAIL'}")
    return all(checks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--closure', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.closure:
        sys.exit(0 if closure() else 1)
    if a.smoke:
        sys.exit(0 if smoke() else 1)

    t0 = time.time()
    with Pool(2) as p:
        per_seed = p.map(_full, SEEDS)
    ok0, d0 = g0_check(per_seed)
    ok1, d1 = g1_check(per_seed)
    ok2, d2 = g2_check(per_seed)
    gates = dict(g0_passed=ok0, g0=d0, g1_passed=ok1, g1=d1, g2_passed=ok2, g2=d2)
    print(f"G0: {'PASS' if ok0 else 'FAIL'}   G1: {'PASS' if ok1 else 'FAIL'}   "
          f"G2: {'PASS' if ok2 else 'FAIL'} (worst fraction {d2['worst_fraction']:.2f})")
    agg = aggregate(per_seed) if (ok0 and ok1) else {}
    preds = evaluate_predictions(agg, ok0 and ok1, ok2)
    verdict = overall_verdict(gates, preds)
    write_outputs(per_seed, agg, preds, verdict, gates, round(time.time() - t0, 1))
    print(f"Done in {round(time.time() - t0, 1)} s. Overall verdict: {verdict}")


if __name__ == '__main__':
    main()
