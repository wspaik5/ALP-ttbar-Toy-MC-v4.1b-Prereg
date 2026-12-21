#!/usr/bin/env python3
"""v3.3 Pre-Registration: Measured-Quantity Fit Term Under Toy Pile-Up.

Repeats the v3.2 pile-up test with the longitudinal fit term Delta chi^2_L computed
from the measured vertex position z_m instead of the true z (v3.2 post-registration,
Section 8.1, first new direction).

Arms (all on the same 50 seeds, the same samples and the same pile-up random numbers):
  T   truth-based fit term, v3.2 overlay      -> the unchanged v3.2 function (control)
  I   identity check: v3.3 code path with the TRUE z and the v3.2 overlay; must equal T
  M   measured z_m in the fit term, v3.2 overlay unchanged (incl. fit noise, v3.2 tau0)
                                               -> primary arm
  M0  measured z_m in the fit term, overlay without the ad hoc fit noise (sensitivity)

Overlay axis: x = s * mu_PU in {0, 25, 50, 100, 200, 400}. The v3.2 overlay depends
only on this product, so x is the single registered axis (evaluated at s = 1, mu = x).

Frozen modules: endcap_sim.py, mtag_v24.py, mtag_v22.py (MD5 verified)
Unchanged v3.2 modules: run_v32_prereg.py, pileup_v32.py (MD5 verified)
New non-frozen module: fitterm_v33.py

Usage:
  python run_v33_prereg.py            # full preregistered run (after DOI freeze)
  python run_v33_prereg.py --closure  # Phase 1 only: arms T and I, gates G0 and G1
  python run_v33_prereg.py --smoke    # code-path test on unregistered seed i = 0;
                                      # prints pass/fail only, no metrics

Pre-registration DOI: 10.5281/zenodo.24738080
Predecessor: 10.5281/zenodo.24694717 (v3.2 post-registration)
"""

import os, sys, json, csv, time, hashlib, argparse
import numpy as np
from multiprocessing import Pool

_DIR = os.path.dirname(os.path.abspath(__file__))
EXPECTED_MD5 = {
    'run_v32_prereg.py':      'c6b7c539ffcaa6fa348953913330dfe4',
    'pileup_v32.py':          '86c676c5600ce758d711be87b880bb4a',
    'v32_prereg_per_seed.csv': '79950becaef018b35be41a5cea174c26',
}
for fname, expected in EXPECTED_MD5.items():
    actual = hashlib.md5(open(os.path.join(_DIR, fname), 'rb').read()).hexdigest()
    if actual != expected:
        sys.exit(f"FATAL: MD5 mismatch for {fname} ({actual} != {expected}).")

sys.path.insert(0, _DIR)
import run_v32_prereg as v32          # verifies frozen MD5s, sets f = 0.25, B = 3.8 T
from run_v32_prereg import endcap_sim, mtag_v24
import pileup_v32 as pu
import fitterm_v33 as ft
assert endcap_sim.F_MAT == 0.25 and endcap_sim.B_FIELD == 3.8, "E3 settings not applied"
print("v3.2 modules and reference data verified (MD5).")

# ── Preregistered parameters ──
SEEDS  = v32.SEEDS                     # i = 50-99
X_GRID = [0, 25, 50, 100, 200, 400]    # x = s * mu_PU
ARMS_P1 = ('T', 'I')                   # Phase 1 (gates)
ARMS_P2 = ('M', 'M0')                  # Phase 2 (registered outcomes)
REL_TOL = 1e-9                         # G1 tolerance (relative), see Section 5.2
P_MARGIN = 0.01                        # P1, P2, P8
P4_TOL = 0.0005                        # P4 step tolerance
P7_FLOOR = 0.90                        # P7
FIELDS = ('ul_full', 'ul_pos', 'B_full', 'S_full', 't_full', 'B_pos', 'S_pos', 't_pos',
          'r_ul', 'overlap', 'a1_ratio', 'sz_median', 'dchi2_median')


# ── Per-configuration evaluation ──
def metrics(conv, sig, dchi2_c, dchi2_s):
    """Everything after the fit term: verbatim copy of v3.2 evaluate_config()
    lines 124-164 (tags, trimming, UL-proxy scan, diagnostics). Arm I checks
    that this copy reproduces the v3.2 function exactly."""
    lam_c = mtag_v24.lam(conv['zm'], conv['sz'], dchi2_c)
    lam_s = mtag_v24.lam(sig['zm'],  sig['sz'],  dchi2_s)
    lam_pos_c = v32.compute_lam_pos(conv['zm'], conv['sz'])
    lam_pos_s = v32.compute_lam_pos(sig['zm'],  sig['sz'])

    rem_full, _, up_full = v32.apply_trim(lam_c, conv['base'])
    rem_pos,  _, up_pos  = v32.apply_trim(lam_pos_c, conv['base'])

    def trimmed(removed):
        d = dict(conv)
        b = conv['base'].copy()
        b[removed] = False
        d['base'] = b
        return d

    sc_full = v32.scan_with_window(sig, trimmed(rem_full), lam_s, lam_c)
    sc_pos  = v32.scan_with_window(sig, trimmed(rem_pos),  lam_pos_s, lam_pos_c)

    overlap = (len(np.intersect1d(up_pos, up_full)) / len(up_pos)) if len(up_pos) else np.nan

    base_idx = np.where(conv['base'])[0]
    near_base = v32.classify_z(conv['zm'][base_idx])
    dz_base = v32.compute_dchi2_z(conv['zm'][base_idx], conv['sz'][base_idx])
    surv = ~np.isin(base_idx, rem_pos)
    near_rem = v32.classify_z(conv['zm'][rem_pos])
    dz_rem = v32.compute_dchi2_z(conv['zm'][rem_pos], conv['sz'][rem_pos])[near_rem]
    dz_surv = dz_base[near_base & surv]
    a1 = (dz_rem.mean() / dz_surv.mean()) if (len(dz_rem) and len(dz_surv)
                                               and dz_surv.mean() > 0) else np.nan

    return dict(ul_full=float(sc_full['limit']), ul_pos=float(sc_pos['limit']),
                B_full=sc_full['B'], S_full=sc_full['S'], t_full=sc_full['t'],
                B_pos=sc_pos['B'],  S_pos=sc_pos['S'],  t_pos=sc_pos['t'],
                r_ul=float(sc_pos['limit'] / sc_full['limit']),
                overlap=float(overlap), a1_ratio=float(a1),
                sz_median=float(np.median(conv['sz'][base_idx])),
                dchi2_median=float(np.median(dchi2_c[base_idx])))


def evaluate_arm(arm, ctx, x):
    if arm == 'T':
        r = v32.evaluate_config(ctx['conv'], ctx['sig'], ctx['dchi2_c0'], ctx['dchi2_s0'],
                                ctx['uz_c'], ctx['uc_c'], ctx['uz_s'], ctx['uc_s'],
                                ctx['tau0'], x, 1.0)
        r = {k: r[k] for k in FIELDS}
    else:
        mode = 'true' if arm == 'I' else 'measured'
        noise = arm in ('I', 'M')
        conv = pu.apply_position(ctx['conv'], x, 1.0, ctx['uz_c'])
        sig  = pu.apply_position(ctx['sig'],  x, 1.0, ctx['uz_s'])
        dchi2_c = ft.dchi2_3d(conv, mode)
        dchi2_s = ft.dchi2_3d(sig, mode)
        if noise:                        # v3.2 overlay term (3), v3.2 tau0 (same seed)
            dchi2_c = pu.apply_fit_noise(dchi2_c, x, 1.0, ctx['tau0'], ctx['uc_c'])
            dchi2_s = pu.apply_fit_noise(dchi2_s, x, 1.0, ctx['tau0'], ctx['uc_s'])
        r = metrics(conv, sig, dchi2_c, dchi2_s)
    r.update(arm=arm, x=x)
    return r


def make_context(i):
    """Samples and pile-up draws for seed i: identical to v3.2 run_seed()."""
    conv = endcap_sim.endcap_conversions(n=1_500_000, seed=100 * i + 5, config='E2')
    sig  = endcap_sim.endcap_signal(v32.M_ALP, n=300_000, seed=100 * i + 11, config='E2')
    conv, _ = endcap_sim.subsample(conv, v32.N_CONV_CAP)
    sig,  _ = endcap_sim.subsample(sig,  v32.N_SIG_CAP)
    dchi2_c0, _ = endcap_sim.compute_dchi2_endcap(conv)
    dchi2_s0, _ = endcap_sim.compute_dchi2_endcap(sig)
    d0 = np.where(np.isfinite(dchi2_c0), dchi2_c0, 0.0)
    tau0 = float(np.median(d0[conv['base']]))
    uz_c, uc_c = pu.draw_pu_normals(len(conv['z']), 100 * i + 77)
    uz_s, uc_s = pu.draw_pu_normals(len(sig['z']),  100 * i + 78)
    return dict(conv=conv, sig=sig, dchi2_c0=dchi2_c0, dchi2_s0=dchi2_s0, tau0=tau0,
                uz_c=uz_c, uc_c=uc_c, uz_s=uz_s, uc_s=uc_s)


def run_seed(i, arms):
    t0 = time.time()
    ctx = make_context(i)
    rows = []
    for arm in arms:
        for x in X_GRID:
            r = evaluate_arm(arm, ctx, x)
            r.update(seed_i=i, tau0=ctx['tau0'])
            rows.append(r)
    return dict(seed_i=i, tau0=ctx['tau0'], rows=rows, time_s=round(time.time() - t0, 1))


def _phase1(i):
    return run_seed(i, ARMS_P1)


def _phase2(i):
    return run_seed(i, ARMS_P2)


# ── Gates ──
def _same(a, b):
    """Exact equality, treating NaN == NaN and None == None."""
    if a is None or b is None:
        return a is b
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return a == b


def g0_check(p1_out):
    """G0: arm I (v3.3 code path, true z) equals arm T (v3.2 function) exactly,
    for every seed, every x and every recorded field."""
    bad = []
    for o in p1_out:
        T = {r['x']: r for r in o['rows'] if r['arm'] == 'T'}
        I = {r['x']: r for r in o['rows'] if r['arm'] == 'I'}
        for x in X_GRID:
            if x not in T or x not in I or not all(_same(T[x][k], I[x][k]) for k in FIELDS):
                bad.append((o['seed_i'], x))
    seeds_ok = sorted(o['seed_i'] for o in p1_out) == SEEDS
    return (seeds_ok and not bad), dict(n_seeds=len(p1_out), seeds_ok=seeds_ok,
                                        mismatches=bad)


def load_v32_reference():
    ref = {}
    with open(os.path.join(_DIR, 'v32_prereg_per_seed.csv')) as f:
        for row in csv.DictReader(f):
            x = float(row['mu']) * float(row['s'])
            ref.setdefault((int(row['seed_i']), x), []).append(row)
    return ref


def g1_check(p1_out):
    """G1: arm T reproduces the archived v3.2 per-seed values for every seed and every x
    (UL_full, UL_pos, R_UL within relative 1e-9; best-cut thresholds identical). Where
    v3.2 has several (mu, s) rows with the same x, every one of them must match.
    Also requires the archived mean R_UL(0) = 1.0374."""
    ref = load_v32_reference()
    bad, max_rel, r0 = [], 0.0, []
    for o in p1_out:
        for r in o['rows']:
            if r['arm'] != 'T':
                continue
            rows = ref.get((o['seed_i'], float(r['x'])), [])
            if not rows:
                bad.append((o['seed_i'], r['x']))
                continue
            for v in rows:
                ok = True
                for k in ('ul_full', 'ul_pos', 'r_ul'):
                    a, b = r[k], float(v[k])
                    if not (np.isfinite(a) and np.isfinite(b)):
                        ok = False
                        continue
                    rel = abs(a - b) / abs(b) if b != 0 else abs(a - b)
                    max_rel = max(max_rel, rel)
                    ok &= rel <= REL_TOL
                for k in ('t_full', 't_pos'):
                    ok &= (str(r[k]) == v[k]) or (r[k] is None and v[k] == '')
                if not ok:
                    bad.append((o['seed_i'], r['x']))
            if r['x'] == 0:
                r0.append(r['r_ul'])
    mean_r0 = float(np.mean(r0)) if r0 else float('nan')
    seeds_ok = sorted(o['seed_i'] for o in p1_out) == SEEDS
    passed = seeds_ok and not bad and round(mean_r0, 4) == 1.0374
    return passed, dict(n_seeds=len(p1_out), seeds_ok=seeds_ok, mismatches=bad,
                        max_rel_deviation=max_rel, mean_r_ul0_T=mean_r0,
                        n_reference_rows=sum(len(v) for v in ref.values()))


def closure():
    t0 = time.time()
    with Pool(2) as p:
        out = p.map(_phase1, SEEDS)
    ok0, d0 = g0_check(out)
    ok1, d1 = g1_check(out)
    print(f"G0 identity (arm I == arm T, {len(SEEDS)} seeds x {len(X_GRID)} x): "
          f"mismatches={len(d0['mismatches'])} -> {'PASS' if ok0 else 'FAIL'}")
    print(f"G1 closure (arm T vs archived v3.2, {d1['n_reference_rows']} reference rows): "
          f"mismatches={len(d1['mismatches'])}  max rel. deviation={d1['max_rel_deviation']:.1e}  "
          f"mean R_UL(0)={d1['mean_r_ul0_T']:.4f} -> {'PASS' if ok1 else 'FAIL'}")
    print(f"Runtime {round(time.time() - t0, 1)} s")
    with open(os.path.join(_DIR, 'v33_prefreeze_closure.json'), 'w') as f:
        json.dump(_clean(dict(g0=dict(passed=ok0, **d0), g1=dict(passed=ok1, **d1),
                              runtime_s=round(time.time() - t0, 1),
                              note='Phase 1 only (arms T and I). No M or M0 output exists.')),
                  f, indent=1, allow_nan=False)
    return ok0 and ok1


def smoke():
    """Code-path test on an UNREGISTERED seed (i = 0), all four arms. Pass/fail only."""
    o = run_seed(0, ARMS_P1 + ARMS_P2)
    checks = [len(o['rows']) == 4 * len(X_GRID)]
    for r in o['rows']:
        checks.append(all(np.isfinite(r[k]) for k in
                          ('ul_full', 'ul_pos', 'r_ul', 'overlap', 'a1_ratio', 'dchi2_median')))
    T = {r['x']: r for r in o['rows'] if r['arm'] == 'T'}
    I = {r['x']: r for r in o['rows'] if r['arm'] == 'I'}
    checks.append(all(_same(T[x][k], I[x][k]) for x in X_GRID for k in FIELDS))
    M = {r['x']: r for r in o['rows'] if r['arm'] == 'M'}
    M0 = {r['x']: r for r in o['rows'] if r['arm'] == 'M0'}
    checks.append(all(_same(M[0][k], M0[0][k]) for k in FIELDS))       # no noise at x = 0
    checks.append(all(T[x]['ul_pos'] == M[x]['ul_pos'] for x in X_GRID))  # lambda_pos arm-free
    print(f"Smoke test (seed i=0, 4 arms x {len(X_GRID)} x, {o['time_s']} s): "
          f"{'PASS' if all(checks) else 'FAIL'}")
    return all(checks)


# ── Preregistered evaluation ──
def _ms(x):
    x = np.asarray(x, float)
    if not np.all(np.isfinite(x)):
        return float('nan'), float('nan')
    return float(x.mean()), float(x.std(ddof=1))


def aggregate(per_seed):
    """Means and seed SDs per arm and x. D is relative to the same arm at x = 0."""
    agg = {}
    for arm in ('T', 'M', 'M0'):
        for x in X_GRID:
            vals = {k: [] for k in ('D_full', 'D_pos', 'R_UL', 'overlap', 'a1', 'med_ratio',
                                    'gap_pos', 'gap_T', 'B_full', 'S_full')}
            for so in per_seed:
                R = {(r['arm'], r['x']): r for r in so['rows']}
                r, r0, t, t0 = R[(arm, x)], R[(arm, 0)], R[('T', x)], R[('T', 0)]
                # np.divide on float64: a zero denominator gives inf/nan (-> NOT
                # EVALUABLE downstream) instead of raising ZeroDivisionError.
                with np.errstate(divide='ignore', invalid='ignore'):
                    df = float(np.divide(np.float64(r['ul_full']), r0['ul_full']))
                    dp = float(np.divide(np.float64(r['ul_pos']), r0['ul_pos']))
                    dft = float(np.divide(np.float64(t['ul_full']), t0['ul_full']))
                    mr = float(np.divide(np.float64(r['dchi2_median']), r0['dchi2_median']))
                vals['D_full'].append(df); vals['D_pos'].append(dp)
                vals['R_UL'].append(r['r_ul']); vals['overlap'].append(r['overlap'])
                vals['a1'].append(r['a1_ratio']); vals['med_ratio'].append(mr)
                vals['gap_pos'].append(df - dp); vals['gap_T'].append(df - dft)
                vals['B_full'].append(r['B_full']); vals['S_full'].append(r['S_full'])
            a = {}
            for name, v in vals.items():
                a[name], a[name + '_sd'] = _ms(v)
            agg[(arm, x)] = a
    return agg


def _gt(value, threshold):
    """value > threshold after rounding to 10 decimals (an exact tie is NOT exceeded)."""
    return round(value, 10) > threshold


def _fin(*v):
    return all(np.isfinite(x) for x in v)


def evaluate_predictions(agg, gates_passed, gate_details):
    v = lambda arm, x, key: agg.get((arm, x), {}).get(key, float('nan'))

    def crit(fn, *vals):
        if not _fin(*vals):
            return None
        return bool(fn(*vals))

    RM = [v('M', x, 'R_UL') for x in X_GRID]
    specs = [
        ('P1', 'Core', 'Measured fit term degrades the full tag more than the truth-based one',
         'mean[D_full^M(200) - D_full^T(200)] > 0.01',
         lambda: crit(lambda a: _gt(a, P_MARGIN), v('M', 200, 'gap_T'))),
        ('P2', 'Core', 'With the measured fit term, the full tag degrades faster than lambda_pos',
         'mean[D_full^M(200) - D_pos(200)] > 0.01',
         lambda: crit(lambda a: _gt(a, P_MARGIN), v('M', 200, 'gap_pos'))),
        ('P3', 'Core', 'Full tag (measured fit term) still improves the toy UL proxy at x = 0',
         'R_UL^M(0) > 1',
         lambda: crit(lambda a: _gt(a, 1.0), v('M', 0, 'R_UL'))),
        ('P4', 'Secondary', 'R_UL^M non-increasing in x',
         'R_UL^M(x_k+1) <= R_UL^M(x_k) + 0.0005 for all steps',
         lambda: crit(lambda *r: all(round(r[j + 1] - r[j], 10) <= P4_TOL
                                     for j in range(len(r) - 1)), *RM)),
        ('P5', 'Secondary', 'Crossover at the strongest overlay', 'R_UL^M(400) < 1',
         lambda: crit(lambda a: round(a, 10) < 1.0, v('M', 400, 'R_UL'))),
        ('P6', 'Diagnostic', 'Removal sets remain distinct (M)', 'overlap^M(200) < 10%',
         lambda: crit(lambda a: a < 0.10, v('M', 200, 'overlap'))),
        ('P7', 'Diagnostic', 'Conversion fit-term median does not fall (M)',
         'mean[med^M(200) / med^M(0)] >= 0.90',
         lambda: crit(lambda a: round(a, 10) >= P7_FLOOR, v('M', 200, 'med_ratio'))),
        ('P8', 'Diagnostic', 'P2 without the ad hoc fit noise (M0)',
         'mean[D_full^M0(200) - D_pos(200)] > 0.01',
         lambda: crit(lambda a: _gt(a, P_MARGIN), v('M0', 200, 'gap_pos'))),
    ]
    out = [dict(id='G0', tier='Gate', description='Identity: v3.3 code path with true z == v3.2',
                criterion='exact, all seeds, all x, all fields',
                status='PASS' if gate_details.get('g0_passed') else 'FAIL'),
           dict(id='G1', tier='Gate', description='Arm T reproduces archived v3.2 per-seed values',
                criterion='all seeds, all x; rel. 1e-9; mean R_UL(0) = 1.0374',
                status='PASS' if gate_details.get('g1_passed') else 'FAIL')]
    for pid, tier, desc, criterion, fn in specs:
        if not gates_passed:
            status = 'NOT EVALUATED'
        else:
            res = fn()
            status = 'NOT EVALUABLE' if res is None else ('CONFIRMED' if res else 'REFUTED')
        out.append(dict(id=pid, tier=tier, description=desc, criterion=criterion,
                        status=status))
    return out


def overall_verdict(preds):
    st = {p['id']: p['status'] for p in preds}
    if st['G0'] != 'PASS' or st['G1'] != 'PASS':
        return 'NOT EVALUATED (gate failed)'
    core = [st['P1'], st['P2'], st['P3']]
    if 'NOT EVALUABLE' in core:
        return 'INDETERMINATE'
    if st['P1'] == 'REFUTED':
        return 'NOT SUPPORTED'
    if st['P2'] == 'CONFIRMED' and st['P3'] == 'CONFIRMED':
        return 'SUPPORTED'
    return 'PARTIAL'


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def write_outputs(per_seed, agg, preds, verdict, gate_details, runtime_s):
    if per_seed:
        with open(os.path.join(_DIR, 'v33_prereg_per_seed.csv'), 'w', newline='') as f:
            keys = ['seed_i', 'arm', 'x', 'tau0'] + list(FIELDS)
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for so in per_seed:
                for r in so['rows']:
                    w.writerow({k: ('' if isinstance(r[k], float) and not np.isfinite(r[k])
                                    else r[k]) for k in keys})
    with open(os.path.join(_DIR, 'v33_prereg_prediction_scorecard.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['ID', 'Tier', 'Description', 'Criterion', 'Status'])
        for p in preds:
            w.writerow([p['id'], p['tier'], p['description'], p['criterion'], p['status']])
        w.writerow(['OVERALL', '', 'Overall verdict (Section 5.3)', '', verdict])
    out = dict(
        config=dict(m_alp_GeV=v32.M_ALP, f_mat=endcap_sim.F_MAT, b_field_T=endcap_sim.B_FIELD,
                    k_trim=v32.K_TRIM, seeds=[SEEDS[0], SEEDS[-1]], x_grid=X_GRID,
                    arms=dict(T='truth z, v3.2 overlay (v3.2 function)',
                              I='identity check: v3.3 path, truth z, v3.2 overlay',
                              M='measured z_m, v3.2 overlay (primary)',
                              M0='measured z_m, overlay without fit noise (sensitivity)'),
                    a_sz=pu.A_SZ, mu_ref=pu.MU_REF,
                    prereg_doi='10.5281/zenodo.24738080',
                    predecessor_doi='10.5281/zenodo.24694717'),
        gates=gate_details,
        aggregate={f"arm={k[0]},x={k[1]}": val for k, val in agg.items()},
        predictions=preds, overall_verdict=verdict,
        per_seed=per_seed, runtime_s=runtime_s)
    with open(os.path.join(_DIR, 'v33_prereg_results.json'), 'w') as f:
        json.dump(_clean(out), f, indent=1, allow_nan=False)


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
    # Phase 1: arms T and I; gates G0 and G1.
    with Pool(2) as p:
        p1 = p.map(_phase1, SEEDS)
    ok0, d0 = g0_check(p1)
    ok1, d1 = g1_check(p1)
    gates = dict(g0_passed=ok0, g0=d0, g1_passed=ok1, g1=d1)
    print(f"G0: {'PASS' if ok0 else 'FAIL'}   G1: {'PASS' if ok1 else 'FAIL'}")
    if not (ok0 and ok1):
        preds = evaluate_predictions({}, False, gates)
        verdict = overall_verdict(preds)
        write_outputs(p1, {}, preds, verdict, gates, round(time.time() - t0, 1))
        print("Stopped: a gate failed; arms M and M0 were not run.")
        sys.exit(1)

    # Phase 2: arms M and M0, only after both gates pass.
    with Pool(2) as p:
        p2 = p.map(_phase2, SEEDS)
    per_seed = []
    for o1, o2 in zip(p1, p2):
        assert o1['seed_i'] == o2['seed_i'] and o1['tau0'] == o2['tau0']
        per_seed.append(dict(seed_i=o1['seed_i'], tau0=o1['tau0'],
                             rows=o1['rows'] + o2['rows'],
                             time_s=o1['time_s'] + o2['time_s']))
    agg = aggregate(per_seed)
    preds = evaluate_predictions(agg, True, gates)
    verdict = overall_verdict(preds)
    write_outputs(per_seed, agg, preds, verdict, gates, round(time.time() - t0, 1))
    print(f"Done in {round(time.time() - t0, 1)} s. Overall verdict: {verdict}")


if __name__ == '__main__':
    main()
