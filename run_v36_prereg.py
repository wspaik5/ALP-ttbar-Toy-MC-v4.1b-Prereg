#!/usr/bin/env python3
"""ALP-ttbar Toy MC v3.6 -- registered runner.

Loss-budget scan of the two-stage scheme (lambda_pos pre-filter, then the full material
tag on the survivors) between eps* = 0.95 and 0.99, and the location of the signal that
stage 1 removes although the full tag would keep it.

New registered seeds i = 100-149 (never used in v3.0-v3.5). Arms T, M, M0 and the overlay
grid x in {0, 25, 50, 100, 200, 400} as in v3.4/v3.5; the v3.4 threshold grid. The two-stage
evaluation is the published v3.5 code path (run_v35_prereg.py, imported unchanged).
No pilot: no v3.6 quantity was computed on any registered seed before the freeze.

Gates
  G0  reproduction: on seeds 50-99 this code path reproduces the published v3.5 per-seed
      rows (full tag, lambda_pos, two-stage at eps* = 0.99, 0.95, 0.90) -- relative 1e-9,
      thresholds identical. Only published quantities are computed on seeds 50-99.
  G1  structure on seeds 100-149: eps1 >= eps*; f_fit non-increasing as eps* decreases;
      the window-tracking scan equals the published scan; 0 <= ell <= 1; and
      UL_2s <= UL_full / (1 - ell) (relative 1e-9), which holds by construction.
  G2  ceiling: for every arm, x and eps*, at most 5% of seeds with the two-stage optimum at
      lambda = 100 and background left.

Usage
  python run_v36_prereg.py --closure   # G0 only (seeds 50-99, published quantities only)
  python run_v36_prereg.py --smoke     # code-path test on pre-freeze seed i = 0; pass/fail only
  python run_v36_prereg.py             # registered run (G0, then seeds 100-149)

Pre-registration DOI: 10.5281/zenodo.24958008
Predecessor: 10.5281/zenodo.24917540 (v3.5 post-registration)
"""

import os, sys, json, csv, time, hashlib, argparse
import numpy as np
from multiprocessing import Pool

_DIR = os.path.dirname(os.path.abspath(__file__))
EXPECTED_MD5 = {
    'run_v35_prereg.py':       'a748663ac862f0180b2de29888a7e784',
    'v35_prereg_per_seed.csv': '6159dffd3e3e4651a17d98203c2bbb6f',
}
for fname, expected in EXPECTED_MD5.items():
    actual = hashlib.md5(open(os.path.join(_DIR, fname), 'rb').read()).hexdigest()
    if actual != expected:
        sys.exit(f"FATAL: MD5 mismatch for {fname} ({actual} != {expected}).")

sys.path.insert(0, _DIR)
import run_v35_prereg as R35          # verifies v3.4, v3.3, v3.2 and frozen modules
from run_v35_prereg import R34, R33, v32
import mtag_v24
print("v3.5 module and reference data verified (MD5).")

# ── Pre-registered parameters ──
SEEDS = list(range(100, 150))                       # registered, new
CLOSURE_SEEDS = list(R35.SEEDS)                     # 50-99, published v3.5
X_GRID = list(R35.X_GRID)
ARMS = ('T', 'M', 'M0')
GRID = R35.GRID
TNUM = R35.TNUM
EPS_TARGETS = (0.99, 0.98, 0.97, 0.95, 0.90)
EPS_V35 = (0.99, 0.95, 0.90)
T_MAX, CEIL_FRAC, REL_TOL = 100.0, 0.05, 1e-9
BAND_Z = np.array([d[0] for d in mtag_v24.DISKS])
BAND_H = np.array([d[2] for d in mtag_v24.DISKS])

C1_LIMIT = 1.005   # rho(0.98), x = 0
C2_LIMIT = 0.50    # f_fit(0.98), x = 0
C3_LIMIT = 1.01    # rho(0.97), x = 0
C4_LIMIT = 0.30    # f_fit(0.97), x = 0
S1_LIMIT = 1.01    # rho(0.95), x = 0  (> : replication of the v3.5 C3 refutation)
S2_LIMIT = 0.25    # f_fit(0.95), x = 0
S4_LIMIT = 0.50    # pooled in-band share of lost signal, eps* = 0.95, x = 0
S5_LIMIT = 0.50    # same, eps* = 0.97
D2_LIMIT = 1.001   # rho(0.99), x = 0


def ek(e):
    return f'{e:.2f}'


def in_band(z):
    """True vertex position inside a material band (|z - Z_d| <= half-width_d)."""
    return (np.abs(np.asarray(z)[:, None] - BAND_Z[None, :]) <= BAND_H[None, :]).any(1)


def scan1w(sig, bkg, lam_s, lam_c):
    """The published v3.4/v3.5 table scan (R34.table_scan, same arithmetic and tie rules),
    also returning the first minimising mass window at the selected threshold."""
    cands = R35.windows(sig, bkg)
    S = np.empty((len(cands), len(GRID))); B = np.empty_like(S)
    ls = np.where(np.isfinite(lam_s), lam_s, -np.inf)
    lc = np.where(np.isfinite(lam_c), lam_c, -np.inf)
    for j, (ms, mb) in enumerate(cands):
        for arr, lam, w, mask in ((S, ls, sig['w'], sig['base'] & ms), (B, lc, bkg['w'], bkg['base'] & mb)):
            l, ww = lam[mask], w[mask]
            o = np.argsort(l, kind='stable'); l, ww = l[o], ww[o]
            pre = np.concatenate([[0.0], np.cumsum(ww)])
            arr[j] = pre[-1] - pre[np.searchsorted(l, TNUM, side='left')]
            arr[j, 0] = ww.sum()
    nup = np.maximum(3.0, 2.0 * np.sqrt(np.maximum(B, 0.0)))
    with np.errstate(divide='ignore'):
        lim = np.where(S > 0, nup / np.where(S > 0, S, 1.0), np.inf)
    jb = np.argmin(lim, axis=0)
    cols = np.arange(len(GRID))
    L = lim[jb, cols]
    k = int(np.argmin(L))
    return dict(limit=float(L[k]), t=GRID[k], S=float(S[jb[k], k]), B=float(B[jb[k], k]),
                sel=sig['base'] & cands[jb[k]][0] & (ls >= TNUM[k]))


def eval_row(arm, ctx, x, eps_list, location=True):
    conv, sig, lam_c, lam_s, lp_c, lp_s, rem_full, rem_pos = R35.tag_arrays(arm, ctx, x)
    tf = R35.trimmed(conv, rem_full)
    sf = R35.scan1(sig, tf, lam_s, lam_c)
    sp = R35.scan1(sig, R35.trimmed(conv, rem_pos), lp_s, lp_c)
    row = dict(arm=arm, x=x, ul_full=sf['limit'], t_full=sf['t'], B_full=sf['B'], S_full=sf['S'],
               ul_pos=sp['limit'], t_pos=sp['t'], B_pos=sp['B'], S_pos=sp['S'])
    if location:
        sw = scan1w(sig, tf, lam_s, lam_c)
        row['scanw_dev'] = abs(sw['limit'] - sf['limit']) / sf['limit']
        row['scanw_same_t'] = (sw['t'] == sf['t'])
        keep = sw['sel']
        inb = in_band(sig['z'])
        w = sig['w']
        row['K_w'] = float(w[keep].sum())
    nb = int(conv['base'].sum())
    for e in eps_list:
        t1, e1 = R35.stage1_threshold(lp_s, sig['w'], sig['base'], e)
        ffit = float((conv['base'] & (lp_c >= t1)).sum()) / nb
        s2 = R35.scan1(R35.trimmed(sig, np.array([], int), lp_s >= t1),
                       R35.trimmed(conv, rem_full, lp_c >= t1), lam_s, lam_c)
        k = ek(e)
        row.update({f't1_{k}': t1, f'eps1_{k}': e1, f'ffit_{k}': ffit, f'ul2s_{k}': s2['limit'],
                    f't2s_{k}': s2['t'], f'B2s_{k}': s2['B'], f'S2s_{k}': s2['S']})
        if location:
            cut = lp_s < t1
            rem = sig['base'] & cut
            lost = keep & cut
            row.update({f'lost_w_{k}': float(w[lost].sum()), f'lostin_w_{k}': float(w[lost & inb].sum()),
                        f'rem_w_{k}': float(w[rem].sum()), f'remin_w_{k}': float(w[rem & inb].sum())})
            row[f'ell_{k}'] = row[f'lost_w_{k}'] / row['K_w'] if row['K_w'] > 0 else float('nan')
    return row


def run_seed(i, eps_list=EPS_TARGETS, location=True):
    t0 = time.time()
    ctx = R33.make_context(i)
    rows = [eval_row(arm, ctx, x, eps_list, location) for arm in ARMS for x in X_GRID]
    for r in rows:
        r['seed_i'] = i
    return dict(seed_i=i, rows=rows, time_s=round(time.time() - t0, 1))


def _registered(i):
    return run_seed(i)


def _closure(i):
    return run_seed(i, EPS_V35, False)


# ── Gates ──
G0_KEYS = (['ul_full', 'B_full', 'S_full', 'ul_pos', 'B_pos', 'S_pos'] +
           [f'{p}_{ek(e)}' for e in EPS_V35 for p in ('t1', 'eps1', 'ffit', 'ul2s', 'B2s', 'S2s')])
G0_T = ['t_full', 't_pos'] + [f't2s_{ek(e)}' for e in EPS_V35]


def _tval(s):
    return None if s in ('', 'None') else float(s)


def g0_check(per_seed):
    ref = {}
    with open(os.path.join(_DIR, 'v35_prereg_per_seed.csv')) as f:
        for r in csv.DictReader(f):
            ref[(int(r['seed_i']), r['arm'], int(r['x']))] = r
    bad, mx = [], 0.0
    for o in per_seed:
        for r in o['rows']:
            q = ref.get((o['seed_i'], r['arm'], r['x']))
            if q is None:
                bad.append((o['seed_i'], r['arm'], r['x'], 'missing')); continue
            for k in G0_KEYS:
                a, b = float(r[k]), float(q[k])
                d = 0.0 if a == b else abs(a - b) / max(abs(b), 1e-300)
                mx = max(mx, d)
                if d > REL_TOL:
                    bad.append((o['seed_i'], r['arm'], r['x'], k))
            for k in G0_T:
                if r[k] != _tval(q[k]):
                    bad.append((o['seed_i'], r['arm'], r['x'], k))
    seeds_ok = sorted(o['seed_i'] for o in per_seed) == CLOSURE_SEEDS
    n = sum(len(o['rows']) for o in per_seed)
    ok = seeds_ok and not bad and n == len(CLOSURE_SEEDS) * len(ARMS) * len(X_GRID)
    return ok, dict(n_rows=n, seeds_ok=seeds_ok, n_mismatches=len(bad), mismatches=bad[:20],
                    max_rel_deviation=mx)


def g1_check(per_seed):
    rows = [r for o in per_seed for r in o['rows']]
    eps_ok = all(r[f'eps1_{ek(e)}'] >= e for r in rows for e in EPS_TARGETS)
    ord_ok = all(r[f'ffit_{ek(a)}'] >= r[f'ffit_{ek(b)}'] for r in rows
                 for a, b in zip(EPS_TARGETS[:-1], EPS_TARGETS[1:]))
    scan_dev = max(r['scanw_dev'] for r in rows)
    scan_ok = scan_dev <= 1e-12 and all(r['scanw_same_t'] for r in rows)
    ell_ok = all(0.0 <= r[f'ell_{ek(e)}'] <= 1.0 for r in rows for e in EPS_TARGETS)
    bound_dev = 0.0
    for r in rows:
        for e in EPS_TARGETS:
            ell = r[f'ell_{ek(e)}']
            if ell < 1.0:
                bound = r['ul_full'] / (1.0 - ell)
                bound_dev = max(bound_dev, (r[f'ul2s_{ek(e)}'] - bound) / bound)
    bound_ok = bound_dev <= REL_TOL
    seeds_ok = sorted(o['seed_i'] for o in per_seed) == SEEDS
    ok = eps_ok and ord_ok and scan_ok and ell_ok and bound_ok and seeds_ok
    return ok, dict(eps1_meets_target=eps_ok, ffit_ordered=ord_ok, scanw_max_rel_dev=scan_dev,
                    scanw_ok=scan_ok, ell_in_range=ell_ok, max_bound_excess=bound_dev,
                    bound_ok=bound_ok, seeds_ok=seeds_ok)


def g2_check(per_seed):
    n = len(per_seed)
    fr = {}
    for arm in ARMS:
        for x in X_GRID:
            rs = [r for o in per_seed for r in o['rows'] if r['arm'] == arm and r['x'] == x]
            for e in EPS_TARGETS:
                k = ek(e)
                bad = sum(1 for r in rs if r[f't2s_{k}'] == T_MAX and r[f'B2s_{k}'] > 0)
                fr[f'{arm},{x},2s_{k}'] = bad / n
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
            for e in EPS_TARGETS:
                k = ek(e)
                for name, vals in ((f'ffit_{k}', [r[f'ffit_{k}'] for r in rs]),
                                   (f'rho_{k}', [r[f'ul2s_{k}'] / r['ul_full'] for r in rs]),
                                   (f'pos_over_2s_{k}', [r['ul_pos'] / r[f'ul2s_{k}'] for r in rs]),
                                   (f'ell_{k}', [r[f'ell_{k}'] for r in rs]),
                                   (f't1_{k}', [r[f't1_{k}'] for r in rs]),
                                   (f'eps1_{k}', [r[f'eps1_{k}'] for r in rs])):
                    a[name], a[name + '_sd'] = _ms(vals)
                lw = sum(r[f'lost_w_{k}'] for r in rs)
                rw = sum(r[f'rem_w_{k}'] for r in rs)
                a[f'inband_lost_{k}'] = sum(r[f'lostin_w_{k}'] for r in rs) / lw if lw > 0 else float('nan')
                a[f'inband_removed_{k}'] = sum(r[f'remin_w_{k}'] for r in rs) / rw if rw > 0 else float('nan')
                a[f'lost_w_total_{k}'] = lw
                a[f'breakeven_ratio_{k}'] = 1.0 - a[f'ffit_{k}']   # c_pos/c_fit below which stage 1 saves cost
            a['R_UL'], a['R_UL_sd'] = _ms([r['ul_pos'] / r['ul_full'] for r in rs])
            agg[f'arm={arm},x={x}'] = a
    return agg


def _r(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 10)


PRED_SPEC = [
    # id, tier, description, criterion, (arm, x, key), comparison, limit
    ('C1', 'Core', 'Two-stage cost at eps* = 0.98 is below 0.5% (M, x = 0)',
     'mean rho(0.98) < 1.005', ('M', 0, 'rho_0.98'), '<', C1_LIMIT),
    ('C2', 'Core', 'eps* = 0.98 sends under half of the conversions to the full fit (M, x = 0)',
     'mean f_fit(0.98) < 0.50', ('M', 0, 'ffit_0.98'), '<', C2_LIMIT),
    ('C3', 'Core', 'Two-stage cost at eps* = 0.97 is below 1% (M, x = 0)',
     'mean rho(0.97) < 1.01', ('M', 0, 'rho_0.97'), '<', C3_LIMIT),
    ('C4', 'Core', 'eps* = 0.97 sends under 30% of the conversions to the full fit (M, x = 0)',
     'mean f_fit(0.97) < 0.30', ('M', 0, 'ffit_0.97'), '<', C4_LIMIT),
    ('S1', 'Secondary', 'The v3.5 C3 refutation replicates on new seeds (M, x = 0)',
     'mean rho(0.95) > 1.01', ('M', 0, 'rho_0.95'), '>', S1_LIMIT),
    ('S2', 'Secondary', 'The v3.5 C2 result replicates on new seeds (M, x = 0)',
     'mean f_fit(0.95) < 0.25', ('M', 0, 'ffit_0.95'), '<', S2_LIMIT),
    ('S3', 'Secondary', 'Cost rises monotonically as eps* falls (M, x = 0)',
     'mean rho(0.98) < mean rho(0.97) < mean rho(0.95)', None, 'order', None),
    ('S4', 'Secondary', 'Most lost signal lies inside a band, eps* = 0.95 (M, x = 0)',
     'pooled in-band share of lost signal > 0.5', ('M', 0, 'inband_lost_0.95'), '>', S4_LIMIT),
    ('S5', 'Secondary', 'Most lost signal lies inside a band, eps* = 0.97 (M, x = 0)',
     'pooled in-band share of lost signal > 0.5', ('M', 0, 'inband_lost_0.97'), '>', S5_LIMIT),
    ('D1', 'Diagnostic', 'The cost at eps* = 0.95 falls under the overlay (M)',
     'mean rho(0.95, x = 400) < mean rho(0.95, x = 0)', None, 'overlay', None),
    ('D2', 'Diagnostic', 'eps* = 0.99 costs almost nothing (M, x = 0)',
     'mean rho(0.99) < 1.001', ('M', 0, 'rho_0.99'), '<', D2_LIMIT),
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
            v = [A('M', 0, 'rho_0.98'), A('M', 0, 'rho_0.97'), A('M', 0, 'rho_0.95')]
            if any(t is None for t in v):
                p.update(value=None, status='NOT EVALUABLE')
            else:
                p.update(value=v, status='CONFIRMED' if v[0] < v[1] < v[2] else 'REFUTED')
        elif cmp == 'overlay':
            v = [A('M', 400, 'rho_0.95'), A('M', 0, 'rho_0.95')]
            if any(t is None for t in v):
                p.update(value=None, status='NOT EVALUABLE')
            else:
                p.update(value=v, status='CONFIRMED' if v[0] < v[1] else 'REFUTED')
        else:
            v = A(*src)
            if v is None:
                p.update(value=None, status='NOT EVALUABLE')
            else:
                ok = v < lim if cmp == '<' else v > lim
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
    if st['C1'] == 'REFUTED' and st['C3'] == 'REFUTED':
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


ROW_KEYS = (['seed_i', 'arm', 'x', 'ul_full', 't_full', 'B_full', 'S_full', 'ul_pos', 't_pos', 'B_pos',
             'S_pos', 'scanw_dev', 'scanw_same_t', 'K_w'] +
            [f'{p}_{ek(e)}' for e in EPS_TARGETS for p in
             ('t1', 'eps1', 'ffit', 'ul2s', 't2s', 'B2s', 'S2s', 'lost_w', 'lostin_w', 'rem_w', 'remin_w', 'ell')])


def write_outputs(per_seed, agg, preds, verdict, gates, runtime_s):
    with open(os.path.join(_DIR, 'v36_prereg_per_seed.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(ROW_KEYS)
        for o in per_seed:
            for r in o['rows']:
                wr.writerow(['' if r.get(k) is None else r.get(k) for k in ROW_KEYS])
    with open(os.path.join(_DIR, 'v36_prereg_prediction_scorecard.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['ID', 'Tier', 'Description', 'Criterion', 'Value', 'Status'])
        for gid, key, desc in (('G0', 'g0_passed', 'Reproduction of the published v3.5 per-seed rows (seeds 50-99)'),
                               ('G1', 'g1_passed', 'Structural checks (seeds 100-149)'),
                               ('G2', 'g2_passed', 'Ceiling criterion for the two-stage optima')):
            wr.writerow([gid, 'Gate', desc, '', '', 'PASS' if gates[key] else 'FAIL'])
        for p in preds:
            wr.writerow([p['id'], p['tier'], p['description'], p['criterion'], p['value'], p['status']])
        wr.writerow(['OVERALL', '', 'Overall verdict', '', '', verdict])
    out = dict(config=dict(seeds=[SEEDS[0], SEEDS[-1]], closure_seeds=[CLOSURE_SEEDS[0], CLOSURE_SEEDS[-1]],
                           x_grid=X_GRID, arms=list(ARMS), grid=list(GRID), eps_targets=list(EPS_TARGETS),
                           t_max=T_MAX, ceil_frac=CEIL_FRAC, prereg_doi='10.5281/zenodo.24958008',
                           predecessor_doi='10.5281/zenodo.24917540'),
               gates=gates, aggregate=agg, predictions=preds, overall_verdict=verdict,
               per_seed=per_seed, runtime_s=runtime_s)
    with open(os.path.join(_DIR, 'v36_prereg_results.json'), 'w') as f:
        json.dump(_clean(out), f, indent=1)


def closure():
    t0 = time.time()
    with Pool(min(os.cpu_count() or 1, 8)) as p:
        per_seed = p.map(_closure, CLOSURE_SEEDS)
    ok, d = g0_check(per_seed)
    out = dict(g0_passed=ok, g0=d, runtime_s=round(time.time() - t0, 1),
               note=('Closure mode: seeds 50-99, published v3.5 quantities only (full tag, lambda_pos, '
                     'two-stage at eps* = 0.99, 0.95, 0.90). No v3.6 quantity (eps* = 0.98, 0.97, '
                     'lost-signal location) was computed, and no seed 100-149 was touched.'))
    with open(os.path.join(_DIR, 'v36_prefreeze_closure.json'), 'w') as f:
        json.dump(_clean(out), f, indent=1)
    print(f"G0 ({d['n_rows']} rows): {'PASS' if ok else 'FAIL'}; mismatches {d['n_mismatches']}; "
          f"max rel dev {d['max_rel_deviation']:.1e}; {out['runtime_s']} s")


def smoke():
    """Code-path test on pre-freeze seed i = 0 (not registered). Pass/fail only; no metric
    is printed or written."""
    o = run_seed(0)
    rows = o['rows']
    need = set(ROW_KEYS) - {'seed_i'}
    ok = (len(rows) == len(ARMS) * len(X_GRID) and all(need <= set(r) for r in rows)
          and all(np.isfinite(r['ul_full']) for r in rows))
    print(f"Smoke test (seed i=0, {len(ARMS)} arms x {len(X_GRID)} x, {o['time_s']} s): "
          f"{'PASS' if ok else 'FAIL'}")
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
    with Pool(min(os.cpu_count() or 1, 8)) as p:
        clo = p.map(_closure, CLOSURE_SEEDS)
    ok0, d0 = g0_check(clo)
    print(f"G0: {'PASS' if ok0 else 'FAIL'}")
    with Pool(min(os.cpu_count() or 1, 8)) as p:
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
