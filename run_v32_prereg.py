#!/usr/bin/env python3
"""v3.2 Pre-Registration: lambda_pos Robustness Under Toy Pile-Up.

Tests whether full-lambda trimming degrades faster than lambda_pos-only trimming
as a toy pile-up (PU) overlay is strengthened (v3.1 post-registration §7.8).

Configuration: E3 (f = 0.25, eta = 2.0, 17-band geometry), m_a = 17 MeV, k = 1%
Seeds: i = 50-99 (50 seeds, identical data seeds to v3.1)
PU scan: mu_PU in {0, 50, 100, 200}, strength s in {0.5, 1, 2} (mu = 0 shared)

Frozen modules: endcap_sim.py, mtag_v24.py, mtag_v22.py (MD5 verified)
New non-frozen module: pileup_v32.py

Usage:
  python run_v32_prereg.py            # full preregistered run (after DOI freeze)
  python run_v32_prereg.py --closure  # G1 check only: mu = 0 vs v3.1 per-seed values
  python run_v32_prereg.py --smoke    # code-path test on unregistered seed i = 0;
                                      # prints pass/fail only, no metrics

Pre-registration DOI: 10.5281/zenodo.24650330
Predecessor: 10.5281/zenodo.24627125 (v3.1 post-registration)
"""

import os, sys, json, csv, time, hashlib, argparse
import numpy as np
from multiprocessing import Pool

_DIR = os.path.dirname(os.path.abspath(__file__))
_FROZEN = os.path.join(_DIR, 'frozen')
EXPECTED_MD5 = {
    'endcap_sim.py': '7daa81b2723a1c13df68ee69b428c2d0',
    'mtag_v24.py':   '39451a2189d71ec4a9d5990eacb54c6e',
    'mtag_v22.py':   'a687701efe4476a999e27b32341c8c39',
}
for fname, expected in EXPECTED_MD5.items():
    actual = hashlib.md5(open(os.path.join(_FROZEN, fname), 'rb').read()).hexdigest()
    if actual != expected:
        sys.exit(f"FATAL: MD5 mismatch for {fname} ({actual} != {expected}).")
print("Frozen modules verified (MD5).")

os.environ['V16_F'] = '0.25'          # E3 material scale, set BEFORE import
os.environ['V16_B'] = '3.8'           # B field fixed by the pre-registration (overrides env)
sys.path.insert(0, _FROZEN)
sys.path.insert(1, _DIR)
import endcap_sim
import mtag_v24
import pileup_v32 as pu
assert endcap_sim.F_MAT == 0.25 and endcap_sim.B_FIELD == 3.8, "E3 settings not applied"

# ── Preregistered parameters ──
M_ALP      = 0.017
N_SIG_CAP  = 50_000
N_CONV_CAP = 100_000
K_TRIM     = 0.01
SEEDS      = list(range(50, 100))
MU_SCAN    = [0, 50, 100, 200]
S_SCAN     = [0.5, 1.0, 2.0]
CONFIGS    = [(0, 1.0)] + [(mu, s) for s in S_SCAN for mu in MU_SCAN if mu > 0]

BAND_Z = np.array(sorted([d[0] for d in mtag_v24.DISKS]))
D_BAND = float(np.diff(BAND_Z).min() / 2.0)     # 17.5 mm
TGRID  = mtag_v24.TGRID


# ── Helpers (identical logic to v3.1 runner) ──
def apply_trim(lam_vals, base_mask, k=K_TRIM):
    base_indices = np.where(base_mask)[0]
    n_rem = int(np.floor(k * len(base_indices)))
    if n_rem == 0:
        e = np.array([], dtype=int)
        return e, e, e
    order = np.argsort(lam_vals[base_indices], kind='stable')
    lower = base_indices[order[:n_rem]]
    upper = base_indices[order[-n_rem:]]
    return np.union1d(lower, upper), lower, upper


def classify_z(zm):
    return np.abs(zm[:, None] - BAND_Z[None, :]).min(axis=1) <= D_BAND


def compute_dchi2_z(zm, sz):
    return (np.abs(zm[:, None] - BAND_Z[None, :]).min(axis=1) / sz) ** 2


def compute_lam_pos(zm, sz):
    return (np.log(mtag_v24.p_sig(zm))
            - np.log(np.maximum(mtag_v24.p_conv(zm, sz), mtag_v24.P_FLOOR)))


def scan_with_window(sig, bkg, lam_sig, lam_conv):
    m = M_ALP
    best = None
    cands = [(np.ones(len(sig['z']), bool), np.ones(len(bkg['z']), bool), None, None)]
    for lo in np.linspace(0, 1.5 * m, 31):
        for hi in (3 * m + 0.01, np.inf):
            cands.append(((sig['m'] > lo) & (sig['m'] < hi),
                          (bkg['m'] > lo) & (bkg['m'] < hi), lo, hi))
    for t in TGRID:
        ts = np.ones(len(sig['z']), bool) if t is None else lam_sig >= t
        tb = np.ones(len(bkg['z']), bool) if t is None else lam_conv >= t
        for ms, mb, lo, hi in cands:
            S = sig['w'][sig['base'] & ts & ms].sum()
            B = bkg['w'][bkg['base'] & tb & mb].sum()
            lim = endcap_sim.upper_limit(S, B)
            if best is None or lim < best['limit']:
                best = dict(limit=lim, t=t, B=float(B), S=float(S))
    return best


def evaluate_config(conv0, sig0, dchi2_c_raw, dchi2_s_raw, uz_c, uc_c, uz_s, uc_s,
                    tau0, mu, s):
    """Apply PU overlay (mu, s) and compute all per-config metrics."""
    conv = pu.apply_position(conv0, mu, s, uz_c)
    sig  = pu.apply_position(sig0,  mu, s, uz_s)
    if mu == 0:
        dchi2_c, dchi2_s = dchi2_c_raw, dchi2_s_raw
    else:
        dchi2_c, _ = endcap_sim.compute_dchi2_endcap(conv)   # uses sz_PU
        dchi2_s, _ = endcap_sim.compute_dchi2_endcap(sig)
    dchi2_c = pu.apply_fit_noise(dchi2_c, mu, s, tau0, uc_c)
    dchi2_s = pu.apply_fit_noise(dchi2_s, mu, s, tau0, uc_s)

    lam_c = mtag_v24.lam(conv['zm'], conv['sz'], dchi2_c)
    lam_s = mtag_v24.lam(sig['zm'],  sig['sz'],  dchi2_s)
    lam_pos_c = compute_lam_pos(conv['zm'], conv['sz'])
    lam_pos_s = compute_lam_pos(sig['zm'],  sig['sz'])

    rem_full, _, up_full = apply_trim(lam_c, conv['base'])
    rem_pos,  _, up_pos  = apply_trim(lam_pos_c, conv['base'])

    def trimmed(removed):
        d = dict(conv)
        b = conv['base'].copy()
        b[removed] = False
        d['base'] = b
        return d

    sc_full = scan_with_window(sig, trimmed(rem_full), lam_s, lam_c)
    sc_pos  = scan_with_window(sig, trimmed(rem_pos),  lam_pos_s, lam_pos_c)

    # Upper-tail overlap |up_pos ∩ up_full| / |up_pos|  (v3.1 A4 definition)
    overlap = (len(np.intersect1d(up_pos, up_full)) / len(up_pos)) if len(up_pos) else np.nan

    # Delta chi^2_z ratio, removed vs surviving near-band (v3.1 A1 definition),
    # evaluated with the PU-degraded measured quantities.
    base_idx = np.where(conv['base'])[0]
    near_base = classify_z(conv['zm'][base_idx])
    dz_base = compute_dchi2_z(conv['zm'][base_idx], conv['sz'][base_idx])
    surv = ~np.isin(base_idx, rem_pos)
    near_rem = classify_z(conv['zm'][rem_pos])
    dz_rem = compute_dchi2_z(conv['zm'][rem_pos], conv['sz'][rem_pos])[near_rem]
    dz_surv = dz_base[near_base & surv]
    a1 = (dz_rem.mean() / dz_surv.mean()) if (len(dz_rem) and len(dz_surv)
                                               and dz_surv.mean() > 0) else np.nan

    return dict(mu=mu, s=s,
                ul_full=float(sc_full['limit']), ul_pos=float(sc_pos['limit']),
                B_full=sc_full['B'], S_full=sc_full['S'], t_full=sc_full['t'],
                B_pos=sc_pos['B'],  S_pos=sc_pos['S'],  t_pos=sc_pos['t'],
                r_ul=float(sc_pos['limit'] / sc_full['limit']),
                overlap=float(overlap), a1_ratio=float(a1),
                sz_median=float(np.median(conv['sz'][base_idx])),
                dchi2_median=float(np.median(dchi2_c[base_idx])))


def run_seed(i, configs=CONFIGS):
    t0 = time.time()
    conv = endcap_sim.endcap_conversions(n=1_500_000, seed=100 * i + 5, config='E2')
    sig  = endcap_sim.endcap_signal(M_ALP, n=300_000, seed=100 * i + 11, config='E2')
    conv, _ = endcap_sim.subsample(conv, N_CONV_CAP)
    sig,  _ = endcap_sim.subsample(sig,  N_SIG_CAP)

    dchi2_c0, _ = endcap_sim.compute_dchi2_endcap(conv)
    dchi2_s0, _ = endcap_sim.compute_dchi2_endcap(sig)
    d0 = np.where(np.isfinite(dchi2_c0), dchi2_c0, 0.0)
    tau0 = float(np.median(d0[conv['base']]))

    uz_c, uc_c = pu.draw_pu_normals(len(conv['z']), 100 * i + 77)
    uz_s, uc_s = pu.draw_pu_normals(len(sig['z']),  100 * i + 78)

    rows = []
    for mu, s in configs:
        r = evaluate_config(conv, sig, dchi2_c0, dchi2_s0, uz_c, uc_c, uz_s, uc_s,
                            tau0, mu, s)
        r.update(seed_i=i, tau0=tau0)
        rows.append(r)
    return dict(seed_i=i, tau0=tau0, rows=rows, time_s=round(time.time() - t0, 1))


def _closure_seed(i):
    return run_seed(i, configs=[(0, 1.0)])


def _pu_seed(i):
    return run_seed(i, configs=CONFIGS[1:])


def g1_check(mu0_out):
    """G1 gate: per-seed exact match of UL_full, UL_pos, R_UL with v3.1 (archived
    precision) for every registered seed, AND mean R_UL(0) = 1.0374.
    Returns (passed, details)."""
    ref = {}
    with open(os.path.join(_DIR, 'v31_reference_inv_a_per_seed.csv')) as f:
        for row in csv.DictReader(f):
            ref[int(row['seed_i'])] = row
    max_dev, ratios, mismatched = 0.0, [], []
    for o in mu0_out:
        r = o['rows'][0]
        v = ref.get(o['seed_i'])
        if v is None or not all(np.isfinite([r['ul_full'], r['ul_pos'], r['r_ul']])):
            mismatched.append(o['seed_i'])
            continue
        dev = max(abs(round(r['ul_full'], 6) - float(v['a3_ul_full'])),
                  abs(round(r['ul_pos'], 6) - float(v['a3_ul_pos'])),
                  abs(round(r['r_ul'], 4) - float(v['a3_ul_ratio'])))
        if dev != 0.0:
            mismatched.append(o['seed_i'])
        max_dev = max(max_dev, dev)
        ratios.append(r['r_ul'])
    mean_r = float(np.mean(ratios)) if ratios else float('nan')
    seeds_ok = (sorted(o['seed_i'] for o in mu0_out) == SEEDS)
    passed = (seeds_ok and not mismatched and np.isfinite(mean_r)
              and round(mean_r, 4) == 1.0374)
    return passed, dict(n_seeds=len(mu0_out), seeds_ok=seeds_ok,
                        mismatched_seeds=mismatched, max_deviation=max_dev,
                        mean_r_ul0=mean_r)


def closure():
    with Pool(2) as p:
        out = p.map(_closure_seed, SEEDS)
    ok, d = g1_check(out)
    print(f"G1 closure: seeds={d['n_seeds']}  mismatched={len(d['mismatched_seeds'])}  "
          f"max per-seed deviation={d['max_deviation']:.2e}  "
          f"mean R_UL(0)={d['mean_r_ul0']:.4f}  -> {'PASS' if ok else 'FAIL'}")
    return ok


def smoke():
    """Code-path test on an UNREGISTERED seed (i = 0). Prints pass/fail only."""
    o = run_seed(0)
    checks = []
    for r in o['rows']:
        checks.append(all(np.isfinite(r[k]) for k in
                          ('ul_full', 'ul_pos', 'r_ul', 'overlap', 'a1_ratio')))
    checks.append(abs(pu.sz_factor(200, 1.0) - 1.5) < 1e-12)
    checks.append(len(o['rows']) == len(CONFIGS) == 10)
    print(f"Smoke test (seed i=0, {len(CONFIGS)} configs, {o['time_s']} s): "
          f"{'PASS' if all(checks) else 'FAIL'}")
    return all(checks)


# ── Preregistered evaluation ──
def _ms(x):
    """(mean, sd) over all seeds; non-finite if any seed value is non-finite."""
    x = np.asarray(x, float)
    if not np.all(np.isfinite(x)):
        return float('nan'), float('nan')
    return float(x.mean()), float(x.std(ddof=1))


def aggregate(per_seed):
    def get(so, mu, s):
        for r in so['rows']:
            if r['mu'] == mu and (mu == 0 or r['s'] == s):
                return r
    agg = {}
    for mu, s in CONFIGS:
        Df, Dp, R, ov, a1 = [], [], [], [], []
        for so in per_seed:
            r0, r = get(so, 0, 1.0), get(so, mu, s)
            with np.errstate(divide='ignore', invalid='ignore'):
                Df.append(r['ul_full'] / r0['ul_full'])
                Dp.append(r['ul_pos'] / r0['ul_pos'])
            R.append(r['r_ul']); ov.append(r['overlap']); a1.append(r['a1_ratio'])
        gap = np.asarray(Df, float) - np.asarray(Dp, float)
        a = {}
        for name, vals in (('D_full', Df), ('D_pos', Dp), ('R_UL', R),
                           ('overlap', ov), ('a1', a1), ('gap', gap)):
            a[name], a[name + '_sd'] = _ms(vals)
        agg[(mu, s)] = a
    return agg


P3_MARGIN = 0.01


def _margin(d_full, d_pos):
    """P3/P5 criterion. The difference is rounded to 10 decimals so that a gap equal
    to 0.01 up to floating-point error counts as NOT exceeding the margin."""
    return round(d_full - d_pos, 10) > P3_MARGIN


def _fin(*v):
    return all(np.isfinite(x) for x in v)


def evaluate_predictions(agg, g1_passed, g1_details):
    """Returns list of dicts with status in
    {PASS, FAIL} (G1) / {CONFIRMED, REFUTED, NOT EVALUABLE, NOT EVALUATED}."""
    A = lambda mu, s=1.0: agg.get((0, 1.0) if mu == 0 else (mu, s), {})

    def crit(fn, *vals):
        if not _fin(*vals):
            return None
        return bool(fn(*vals))

    def v(mu, key, s=1.0):
        return A(mu, s).get(key, float('nan'))

    R = [v(m, 'R_UL') for m in MU_SCAN]
    specs = [
        ('P1', 'Core', 'Full-tag UL proxy degrades', 'D_full(200) > 1',
         lambda: crit(lambda a: a > 1.0, v(200, 'D_full'))),
        ('P2', 'Core', 'lambda_pos UL proxy also degrades', 'D_pos(200) > 1',
         lambda: crit(lambda a: a > 1.0, v(200, 'D_pos'))),
        ('P3', 'Core', 'Full tag degrades faster', 'D_full(200) - D_pos(200) > 0.01',
         lambda: crit(lambda a, b: _margin(a, b), v(200, 'D_full'), v(200, 'D_pos'))),
        ('P4', 'Secondary', 'R_UL non-increasing in mu',
         'R_UL(0)>=R_UL(50)>=R_UL(100)>=R_UL(200)',
         lambda: crit(lambda *r: all(r[j] >= r[j + 1] for j in range(3)), *R)),
        ('P5', 'Secondary', 'P3 insensitive to strength', 'P3 criterion at s=0.5 and s=2',
         lambda: crit(lambda a, b, c, d: _margin(a, b) and _margin(c, d),
                      v(200, 'D_full', 0.5), v(200, 'D_pos', 0.5),
                      v(200, 'D_full', 2.0), v(200, 'D_pos', 2.0))),
        ('P6', 'Diagnostic', 'Removal sets remain distinct', 'overlap(200) < 10%',
         lambda: crit(lambda a: a < 0.10, v(200, 'overlap'))),
        ('P7', 'Diagnostic', 'A1 signal persists', 'Dchi2_z ratio(200) > 2.0',
         lambda: crit(lambda a: a > 2.0, v(200, 'a1'))),
        ('P8', 'Diagnostic', 'Crossover at strongest PU', 'R_UL(200, s=2) < 1',
         lambda: crit(lambda a: a < 1.0, v(200, 'R_UL', 2.0))),
    ]
    out = [dict(id='G1', tier='Gate', description='mu=0 closure with v3.1',
                criterion='per-seed exact; mean R_UL(0) = 1.0374',
                value=g1_details.get('mean_r_ul0'),
                status='PASS' if g1_passed else 'FAIL')]
    for pid, tier, desc, criterion, fn in specs:
        if not g1_passed:
            status = 'NOT EVALUATED'
        else:
            res = fn()
            status = 'NOT EVALUABLE' if res is None else ('CONFIRMED' if res else 'REFUTED')
        out.append(dict(id=pid, tier=tier, description=desc, criterion=criterion,
                        status=status))
    return out


def overall_verdict(preds):
    st = {p['id']: p['status'] for p in preds}
    if st['G1'] != 'PASS':
        return 'NOT EVALUATED (G1 failed)'
    core = [st['P1'], st['P2'], st['P3']]
    if 'NOT EVALUABLE' in core:
        return 'INDETERMINATE'
    if st['P3'] == 'REFUTED':
        return 'NOT SUPPORTED'
    if st['P1'] == 'CONFIRMED' and st['P2'] == 'CONFIRMED':
        return 'SUPPORTED'
    return 'PARTIAL'


def _clean(x):
    """JSON-safe: NaN/inf -> None, numpy -> python."""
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


def write_outputs(per_seed, agg, preds, verdict, g1_details, runtime_s):
    if per_seed:
        with open(os.path.join(_DIR, 'v32_prereg_per_seed.csv'), 'w', newline='') as f:
            keys = list(per_seed[0]['rows'][0].keys())
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for so in per_seed:
                for r in so['rows']:
                    w.writerow({k: ('' if isinstance(r[k], float) and not np.isfinite(r[k])
                                    else r[k]) for k in keys})
    with open(os.path.join(_DIR, 'v32_prereg_prediction_scorecard.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['ID', 'Tier', 'Description', 'Criterion', 'Status'])
        for p in preds:
            w.writerow([p['id'], p['tier'], p['description'], p['criterion'], p['status']])
        w.writerow(['OVERALL', '', 'Overall verdict (Section 5.2)', '', verdict])
    out = dict(
        config=dict(m_alp_GeV=M_ALP, f_mat=endcap_sim.F_MAT, b_field_T=endcap_sim.B_FIELD,
                    k_trim=K_TRIM, seeds=[SEEDS[0], SEEDS[-1]], mu_scan=MU_SCAN,
                    s_scan=S_SCAN, a_sz=pu.A_SZ, mu_ref=pu.MU_REF,
                    prereg_doi='10.5281/zenodo.24650330',
                    predecessor_doi='10.5281/zenodo.24627125'),
        g1=g1_details,
        aggregate={f"mu={k[0]},s={k[1]}": v for k, v in agg.items()},
        predictions=preds, overall_verdict=verdict,
        per_seed=per_seed, runtime_s=runtime_s)
    with open(os.path.join(_DIR, 'v32_prereg_results.json'), 'w') as f:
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
    # Phase 1: mu = 0 only, G1 gate with per-seed comparison.
    with Pool(2) as p:
        mu0 = p.map(_closure_seed, SEEDS)
    g1_passed, g1_details = g1_check(mu0)
    print(f"G1: {'PASS' if g1_passed else 'FAIL'} "
          f"(mismatched seeds: {len(g1_details['mismatched_seeds'])})")
    if not g1_passed:
        preds = evaluate_predictions({}, False, g1_details)
        verdict = overall_verdict(preds)
        write_outputs(mu0, {}, preds, verdict, g1_details, round(time.time() - t0, 1))
        print("Stopped: G1 failed; mu > 0 configurations were not run.")
        sys.exit(1)

    # Phase 2: mu > 0 configurations, only after G1 passes.
    with Pool(2) as p:
        pu_out = p.map(_pu_seed, SEEDS)
    per_seed = []
    for o0, o1 in zip(mu0, pu_out):
        assert o0['seed_i'] == o1['seed_i'] and o0['tau0'] == o1['tau0']
        per_seed.append(dict(seed_i=o0['seed_i'], tau0=o0['tau0'],
                             rows=o0['rows'] + o1['rows'],
                             time_s=o0['time_s'] + o1['time_s']))
    agg = aggregate(per_seed)
    preds = evaluate_predictions(agg, True, g1_details)
    verdict = overall_verdict(preds)
    write_outputs(per_seed, agg, preds, verdict, g1_details, round(time.time() - t0, 1))
    print(f"Done in {round(time.time() - t0, 1)} s. Overall verdict: {verdict}")


if __name__ == '__main__':
    main()
