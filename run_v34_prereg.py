#!/usr/bin/env python3
"""v3.4 Pre-Registration: Measured-Quantity Fit Term on an Extended Threshold Grid.

Re-tests the v3.3 question with an extended threshold grid and a pre-registered ceiling check (v3.3 post-registration,
Section 8.1, first and second new directions). In v3.3 the registered grid ended at
lambda = 25 and the arm-M best cut at x = 0 sat on that ceiling in all 50 seeds.

Arms (same 50 seeds, samples and pile-up random numbers as v3.2 and v3.3):
  T   truth-based fit term, v3.2 overlay (the unchanged v3.2 function)
  I   identity check (Phase 1 only): v3.3 code path with true z; must equal T
  M   measured z_m in the fit term, v3.2 overlay incl. fit noise   -> primary arm
  M0  measured z_m, overlay without the ad hoc fit noise            -> sensitivity

Threshold grids:
  registered (v3.2/v3.3): None, -4, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12, 16, 25
  v3.4:                   None, -4, -3, ..., 80 (step 1), 82, 84, ..., 100 (step 2)
  The v3.4 grid contains every registered threshold. It was chosen on pre-freeze seeds
  i = 0-19 (prefreeze_grid_scan_v34.py), which are not used here.

Gates: G0, G1 (as v3.3); G2 scan equivalence; G3 ceiling criterion on the v3.4 grid.

Frozen modules: endcap_sim.py, mtag_v24.py, mtag_v22.py (MD5 verified)
Unchanged v3.2/v3.3 modules: run_v32_prereg.py, pileup_v32.py, run_v33_prereg.py,
fitterm_v33.py (MD5 verified)

Usage:
  python run_v34_prereg.py            # full pre-registered run (after DOI freeze)
  python run_v34_prereg.py --closure  # Phase 1 only: arms T and I, gates G0 and G1
  python run_v34_prereg.py --smoke    # code-path test on pre-freeze seed i = 0; pass/fail only

Pre-registration DOI: 10.5281/zenodo.24772514
Predecessor: 10.5281/zenodo.24750810 (v3.3 post-registration)
"""

import os, sys, json, csv, time, hashlib, argparse
import numpy as np
from multiprocessing import Pool

_DIR = os.path.dirname(os.path.abspath(__file__))
EXPECTED_MD5 = {
    'run_v33_prereg.py': '67444f7365bf1d6f2375a4cae515c9a1',
    'fitterm_v33.py':    'c80d86b3a01469ac8c8edd3104b2f4f2',
}
for fname, expected in EXPECTED_MD5.items():
    actual = hashlib.md5(open(os.path.join(_DIR, fname), 'rb').read()).hexdigest()
    if actual != expected:
        sys.exit(f"FATAL: MD5 mismatch for {fname} ({actual} != {expected}).")

sys.path.insert(0, _DIR)
import run_v33_prereg as R33          # verifies v3.2 modules, frozen modules, reference CSV
from run_v33_prereg import v32, endcap_sim, pu
print("v3.3 modules verified (MD5).")

# ── Pre-registered parameters ──
SEEDS = R33.SEEDS                                  # i = 50-99
X_GRID = R33.X_GRID                                # [0, 25, 50, 100, 200, 400]
ARMS = ('T', 'M', 'M0')
REG_GRID = tuple(v32.TGRID)
V34_GRID = (None,) + tuple(float(t) for t in range(-4, 81)) + tuple(float(t) for t in range(82, 101, 2))
assert all(t is None or float(t) in V34_GRID for t in REG_GRID)
T_MAX = 100.0
CEIL_FRAC = 0.05                                   # G3
EQ_TOL = 1e-9                                      # G2
REF_PRIMARY, REF_SECONDARY = 0, 50
C1_MARGIN = 0.01
C2_MARGIN = -0.005
S2_TOL = 0.0005
D1_LIMIT = 1.02
D2_LIMIT = 0.01

_ORIG_SCAN = v32.scan_with_window
_CAPTURE = []


def table_scan(sig, bkg, lam_sig, lam_conv):
    """Best toy UL proxy for every threshold of V34_GRID, minimised over the registered
    mass windows (same candidates and order as v32.scan_with_window). Returns the best
    point on V34_GRID; the best point on REG_GRID is stored in _CAPTURE."""
    m = v32.M_ALP
    cands = [(np.ones(len(sig['z']), bool), np.ones(len(bkg['z']), bool))]
    for lo in np.linspace(0, 1.5 * m, 31):
        for hi in (3 * m + 0.01, np.inf):
            cands.append(((sig['m'] > lo) & (sig['m'] < hi), (bkg['m'] > lo) & (bkg['m'] < hi)))
    tnum = np.array([-np.inf if t is None else t for t in V34_GRID])
    S = np.empty((len(cands), len(V34_GRID))); B = np.empty_like(S)
    ls = np.where(np.isfinite(lam_sig), lam_sig, -np.inf)
    lc = np.where(np.isfinite(lam_conv), lam_conv, -np.inf)
    for j, (ms, mb) in enumerate(cands):
        for arr, lam, w, mask in ((S, ls, sig['w'], sig['base'] & ms),
                                  (B, lc, bkg['w'], bkg['base'] & mb)):
            l, ww = lam[mask], w[mask]
            o = np.argsort(l, kind='stable')
            l, ww = l[o], ww[o]
            pre = np.concatenate([[0.0], np.cumsum(ww)])
            arr[j] = pre[-1] - pre[np.searchsorted(l, tnum, side='left')]
            arr[j, 0] = ww.sum()                   # t = None: no threshold
    nup = np.maximum(3.0, 2.0 * np.sqrt(np.maximum(B, 0.0)))
    with np.errstate(divide='ignore'):
        lim = np.where(S > 0, nup / np.where(S > 0, S, 1.0), np.inf)
    jb = np.argmin(lim, axis=0)
    cols = np.arange(len(V34_GRID))
    L, SS, BB = lim[jb, cols], S[jb, cols], B[jb, cols]

    def best(idx):
        k = idx[int(np.argmin(L[idx]))]           # first minimum in grid order
        return dict(limit=float(L[k]), t=V34_GRID[k], B=float(BB[k]), S=float(SS[k]))
    reg_idx = [V34_GRID.index(None if t is None else float(t)) for t in REG_GRID]
    _CAPTURE.append(best(reg_idx))
    return best(list(range(len(V34_GRID))))


def eval_row(arm, ctx, x, check_equivalence):
    """One (arm, x): v3.4-grid scan, registered-grid scan from the same table, and
    (for G2) the original v3.2 scan on the registered grid."""
    _CAPTURE.clear()
    v32.scan_with_window = table_scan
    try:
        r = R33.evaluate_arm(arm, ctx, x)
    finally:
        v32.scan_with_window = _ORIG_SCAN
    reg_full, reg_pos = _CAPTURE[0], _CAPTURE[1]
    row = dict(arm=arm, x=x,
               ul_full=r['ul_full'], ul_pos=r['ul_pos'], r_ul=r['r_ul'],
               t_full=r['t_full'], B_full=r['B_full'], S_full=r['S_full'],
               t_pos=r['t_pos'], B_pos=r['B_pos'], S_pos=r['S_pos'],
               reg_ul_full=reg_full['limit'], reg_ul_pos=reg_pos['limit'],
               reg_t_full=reg_full['t'], reg_t_pos=reg_pos['t'],
               reg_r_ul=reg_pos['limit'] / reg_full['limit'],
               overlap=r['overlap'], dchi2_median=r['dchi2_median'])
    if check_equivalence:
        o = R33.evaluate_arm(arm, ctx, x)          # original scan, registered grid
        dev = max(abs(reg_full['limit'] - o['ul_full']) / o['ul_full'],
                  abs(reg_pos['limit'] - o['ul_pos']) / o['ul_pos'])
        same_t = (reg_full['t'] == o['t_full']) and (reg_pos['t'] == o['t_pos'])
        row.update(eq_dev=float(dev), eq_same_t=bool(same_t))
    return row


def run_seed_p2(i, check_equivalence=True):
    t0 = time.time()
    ctx = R33.make_context(i)
    rows = [eval_row(arm, ctx, x, check_equivalence) for arm in ARMS for x in X_GRID]
    for r in rows:
        r['seed_i'] = i
    return dict(seed_i=i, tau0=ctx['tau0'], rows=rows, time_s=round(time.time() - t0, 1))


def _phase2(i):
    return run_seed_p2(i, True)


# ── Gates G2 and G3 ──
def g2_check(per_seed):
    devs = [r['eq_dev'] for o in per_seed for r in o['rows']]
    same = all(r['eq_same_t'] for o in per_seed for r in o['rows'])
    mx = max(devs) if devs else float('nan')
    ok = bool(devs) and mx <= EQ_TOL and same and sorted(o['seed_i'] for o in per_seed) == SEEDS
    return ok, dict(max_rel_deviation=mx, thresholds_identical=same, n_rows=len(devs))


def g3_check(per_seed):
    worst, table = 0.0, {}
    for arm in ARMS:
        for x in X_GRID:
            for tag in ('full', 'pos'):
                n = sum(1 for o in per_seed for r in o['rows']
                        if r['arm'] == arm and r['x'] == x and r[f't_{tag}'] == T_MAX
                        and r[f'B_{tag}'] > 0)
                f = n / len(per_seed)
                table[f"{arm},{x},{tag}"] = f
                worst = max(worst, f)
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
        for arm in ARMS:
            for x in X_GRID:
                a = agg.setdefault((arm, x), {})
                r = R[(arm, x)]
                with np.errstate(divide='ignore', invalid='ignore'):
                    for ref in (REF_PRIMARY, REF_SECONDARY):
                        df = r['ul_full'] / R[(arm, ref)]['ul_full']
                        dp = r['ul_pos'] / R[(arm, ref)]['ul_pos']
                        dt = R[('T', x)]['ul_full'] / R[('T', ref)]['ul_full']
                        a.setdefault(f'D_full_ref{ref}', []).append(df)
                        a.setdefault(f'D_pos_ref{ref}', []).append(dp)
                        a.setdefault(f'gap_T_ref{ref}', []).append(df - dt)
                        a.setdefault(f'gap_pos_ref{ref}', []).append(df - dp)
                    a.setdefault('R_UL', []).append(r['r_ul'])
                    a.setdefault('R_UL_reg', []).append(r['reg_r_ul'])
                    a.setdefault('UL_full_over_T', []).append(r['ul_full'] / R[('T', x)]['ul_full'])
                    a.setdefault('B_full', []).append(r['B_full'])
                    a.setdefault('t_full', []).append(r['t_full'] if r['t_full'] is not None else np.nan)
    out = {}
    for k, d in agg.items():
        out[k] = {}
        for name, v in d.items():
            out[k][name], out[k][name + '_sd'] = _ms(v)
    return out


def _r(v):
    return round(v, 10)


def evaluate_predictions(agg, gates_ok, g3_ok):
    v = lambda arm, x, key: agg.get((arm, x), {}).get(key, float('nan'))

    def crit(fn, *vals):
        return None if not all(np.isfinite(x) for x in vals) else bool(fn(*vals))

    RM = [v('M', x, 'R_UL') for x in X_GRID]
    specs = [
        ('C1', 'Core', 'Truth-input effect on the full tag is small (M, reference x = 0)',
         'mean[D_full^M(200) - D_full^T(200)] < 0.01',
         lambda: crit(lambda a: _r(a) < C1_MARGIN, v('M', 200, 'gap_T_ref0'))),
        ('C2', 'Core', 'With the measured fit term the full tag still degrades less than lambda_pos',
         'mean[D_full^M(200) - D_pos(200)] < -0.005 (reference x = 0)',
         lambda: crit(lambda a: _r(a) < C2_MARGIN, v('M', 200, 'gap_pos_ref0'))),
        ('C3', 'Core', 'Full tag (measured fit term) improves the toy UL proxy at x = 0',
         'mean R_UL^M(0) > 1',
         lambda: crit(lambda a: _r(a) > 1.0, v('M', 0, 'R_UL'))),
        ('S1', 'Secondary', 'C1 and C2 hold with reference x = 50',
         'gap_T^M(200) < 0.01 and gap_pos^M(200) < -0.005, reference x = 50',
         lambda: crit(lambda a, b: _r(a) < C1_MARGIN and _r(b) < C2_MARGIN,
                      v('M', 200, 'gap_T_ref50'), v('M', 200, 'gap_pos_ref50'))),
        ('S2', 'Secondary', 'R_UL^M does not decrease with x',
         'R_UL^M(x_k+1) >= R_UL^M(x_k) - 0.0005 for all steps',
         lambda: crit(lambda *r: all(_r(r[j + 1] - r[j]) >= -S2_TOL for j in range(len(r) - 1)), *RM)),
        ('S3', 'Secondary', 'Full tag still preferred at the strongest overlay', 'mean R_UL^M(400) > 1',
         lambda: crit(lambda a: _r(a) > 1.0, v('M', 400, 'R_UL'))),
        ('S4', 'Secondary', 'C1 and C2 hold without the ad hoc fit noise (M0, reference x = 0)',
         'gap_T^M0(200) < 0.01 and gap_pos^M0(200) < -0.005',
         lambda: crit(lambda a, b: _r(a) < C1_MARGIN and _r(b) < C2_MARGIN,
                      v('M0', 200, 'gap_T_ref0'), v('M0', 200, 'gap_pos_ref0'))),
        ('D1', 'Diagnostic', 'Cost of the measured fit term at x = 0 is small',
         'mean[UL_full^M(0) / UL_full^T(0)] < 1.02',
         lambda: crit(lambda a: _r(a) < D1_LIMIT, v('M', 0, 'UL_full_over_T'))),
        ('D2', 'Diagnostic', 'Arm T is insensitive to the grid change',
         '|mean R_UL^T(0) (v3.4 grid) - mean R_UL^T(0) (registered grid)| < 0.01',
         lambda: crit(lambda a, b: abs(_r(a - b)) < D2_LIMIT, v('T', 0, 'R_UL'), v('T', 0, 'R_UL_reg'))),
    ]
    out = []
    for pid, tier, desc, criterion, fn in specs:
        if not gates_ok:
            status = 'NOT EVALUATED'
        elif not g3_ok:
            status = 'NOT EVALUABLE'
        else:
            res = fn()
            status = 'NOT EVALUABLE' if res is None else ('CONFIRMED' if res else 'REFUTED')
        out.append(dict(id=pid, tier=tier, description=desc, criterion=criterion, status=status))
    return out


def overall_verdict(gates, preds):
    if not (gates['g0_passed'] and gates['g1_passed'] and gates.get('g2_passed', False)):
        return 'NOT EVALUATED (gate failed)'
    if not gates.get('g3_passed', False):
        return 'INDETERMINATE (grid ceiling criterion G3 failed)'
    st = {p['id']: p['status'] for p in preds}
    core = [st['C1'], st['C2'], st['C3']]
    if 'NOT EVALUABLE' in core:
        return 'INDETERMINATE'
    if st['C2'] == 'REFUTED':
        return 'NOT SUPPORTED'
    if all(c == 'CONFIRMED' for c in core):
        return 'SUPPORTED'
    return 'PARTIAL'


_clean = R33._clean


def write_outputs(p1, per_seed, agg, preds, verdict, gates, runtime_s):
    keys = ['seed_i', 'arm', 'x', 'ul_full', 'ul_pos', 'r_ul', 't_full', 'B_full', 'S_full',
            't_pos', 'B_pos', 'S_pos', 'reg_ul_full', 'reg_ul_pos', 'reg_r_ul', 'reg_t_full',
            'reg_t_pos', 'overlap', 'dchi2_median', 'eq_dev', 'eq_same_t']
    if per_seed:
        with open(os.path.join(_DIR, 'v34_prereg_per_seed.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for o in per_seed:
                for r in o['rows']:
                    w.writerow({k: ('' if isinstance(r.get(k), float) and not np.isfinite(r[k])
                                    else r.get(k)) for k in keys})
    with open(os.path.join(_DIR, 'v34_prereg_prediction_scorecard.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['ID', 'Tier', 'Description', 'Criterion', 'Status'])
        for gid, desc in (('G0', 'Identity: v3.3 code path with true z == v3.2'),
                          ('G1', 'Arm T reproduces archived v3.2 per-seed values'),
                          ('G2', 'Vectorised scan == original scan on the registered grid'),
                          ('G3', 'Ceiling criterion on the v3.4 grid')):
            key = gid.lower() + '_passed'
            w.writerow([gid, 'Gate', desc, '', 'PASS' if gates.get(key) else
                        ('NOT RUN' if key not in gates else 'FAIL')])
        for p in preds:
            w.writerow([p['id'], p['tier'], p['description'], p['criterion'], p['status']])
        w.writerow(['OVERALL', '', 'Overall verdict', '', verdict])
    out = dict(config=dict(seeds=[SEEDS[0], SEEDS[-1]], x_grid=X_GRID, arms=list(ARMS),
                           registered_grid=list(REG_GRID), v34_grid=list(V34_GRID), t_max=T_MAX,
                           ceil_frac=CEIL_FRAC, prereg_doi='10.5281/zenodo.24772514',
                           predecessor_doi='10.5281/zenodo.24750810'),
               gates=gates, aggregate={f"arm={k[0]},x={k[1]}": a for k, a in agg.items()},
               predictions=preds, overall_verdict=verdict,
               phase1=p1, per_seed=per_seed, runtime_s=runtime_s)
    with open(os.path.join(_DIR, 'v34_prereg_results.json'), 'w') as f:
        json.dump(_clean(out), f, indent=1, allow_nan=False)


def closure():
    t0 = time.time()
    with Pool(2) as p:
        out = p.map(R33._phase1, SEEDS)
    ok0, d0 = R33.g0_check(out)
    ok1, d1 = R33.g1_check(out)
    print(f"G0 identity: mismatches={len(d0['mismatches'])} -> {'PASS' if ok0 else 'FAIL'}")
    print(f"G1 closure: mismatches={len(d1['mismatches'])}  max rel. deviation="
          f"{d1['max_rel_deviation']:.1e}  mean R_UL(0)={d1['mean_r_ul0_T']:.4f} -> "
          f"{'PASS' if ok1 else 'FAIL'}")
    with open(os.path.join(_DIR, 'v34_prefreeze_closure.json'), 'w') as f:
        json.dump(_clean(dict(g0=dict(passed=ok0, **d0), g1=dict(passed=ok1, **d1),
                              runtime_s=round(time.time() - t0, 1),
                              note='Phase 1 only (arms T and I, registered grid). '
                                   'No v3.4-grid output exists for seeds 50-99.')),
                  f, indent=1, allow_nan=False)
    return ok0 and ok1


def smoke():
    """Code-path test on pre-freeze seed i = 0 (not a registered seed). Pass/fail only."""
    o = run_seed_p2(0, True)
    checks = [len(o['rows']) == len(ARMS) * len(X_GRID)]
    checks += [np.isfinite(r['ul_full']) and np.isfinite(r['ul_pos']) for r in o['rows']]
    checks.append(max(r['eq_dev'] for r in o['rows']) <= EQ_TOL)
    checks.append(all(r['eq_same_t'] for r in o['rows']))
    checks.append(all(r['ul_full'] <= r['reg_ul_full'] * (1 + 1e-12) for r in o['rows']))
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
    with Pool(2) as p:                                   # Phase 1: G0, G1
        p1 = p.map(R33._phase1, SEEDS)
    ok0, d0 = R33.g0_check(p1)
    ok1, d1 = R33.g1_check(p1)
    gates = dict(g0_passed=ok0, g0=d0, g1_passed=ok1, g1=d1)
    p1_slim = [dict(seed_i=o['seed_i'], time_s=o['time_s']) for o in p1]
    print(f"G0: {'PASS' if ok0 else 'FAIL'}   G1: {'PASS' if ok1 else 'FAIL'}")
    if not (ok0 and ok1):
        preds = evaluate_predictions({}, False, False)
        verdict = overall_verdict(gates, preds)
        write_outputs(p1_slim, [], {}, preds, verdict, gates, round(time.time() - t0, 1))
        print("Stopped: a gate failed; Phase 2 was not run.")
        sys.exit(1)

    with Pool(2) as p:                                   # Phase 2: arms T, M, M0
        per_seed = p.map(_phase2, SEEDS)
    ok2, d2 = g2_check(per_seed)
    ok3, d3 = g3_check(per_seed)
    gates.update(g2_passed=ok2, g2=d2, g3_passed=ok3, g3=d3)
    print(f"G2: {'PASS' if ok2 else 'FAIL'} (max rel dev {d2['max_rel_deviation']:.1e})   "
          f"G3: {'PASS' if ok3 else 'FAIL'} (worst fraction {d3['worst_fraction']:.2f})")
    agg = aggregate(per_seed) if ok2 else {}
    preds = evaluate_predictions(agg, ok0 and ok1 and ok2, ok3)
    verdict = overall_verdict(gates, preds)
    write_outputs(p1_slim, per_seed, agg, preds, verdict, gates, round(time.time() - t0, 1))
    print(f"Done in {round(time.time() - t0, 1)} s. Overall verdict: {verdict}")


if __name__ == '__main__':
    main()
