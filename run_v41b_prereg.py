#!/usr/bin/env python3
"""ALP-ttbar Toy MC v4.1b pre-registered runner.

Follow-up of the v4.0c exploratory pilot (DOI 10.5281/zenodo.25236454): near/far material
categories in a joint dielectron mass fit after the full-tag cut, in the simplified LHCb VELO
geometry of v4.0, with the v4.1 fit-term variants L0 (baseline) and L1 (no longitudinal term).

Modes
  --closure   G0 (pilot reproduction on its published seeds 450-457, calibration 460) and
              G0b (v4.1 published rows, seeds 500-509); writes v41b_prefreeze_closure.json
  --smoke     pass/fail only, on unregistered seeds 0-3 (calibration 4-5), two bootstrap draws
  (none)      registered run: G0 + G0b, then calibration seeds 800-849 and evaluation seeds
              700-799. Writes v41b_registered_closure.json and the v41b_prereg_* outputs.

No registered seed (700-849) is read before the pre-registration is published.
"""
import os, sys, json, csv, time, hashlib, argparse, statistics, platform
import numpy as np
import scipy
import multiprocessing as mp
from scipy.optimize import brentq
from scipy.special import pdtrik

_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)


def _md5(f):
    return hashlib.md5(open(os.path.join(_DIR, f), 'rb').read()).hexdigest()


R41_MD5 = 'c27bb40759990883f5d2de2d53ae49c1'
if _md5('run_v41_prereg.py') != R41_MD5:
    sys.exit('run_v41_prereg.py does not match the published v4.1 runner (MD5).')
import run_v41_prereg as R41               # verifies fitterm_v41, v4.0b ... v3.2 and frozen modules
from run_v41_prereg import R33, R35, endcap_sim, set_state, state_ok, variant_ctx, identity_l0, restore
print(f"v4.1 runner verified (MD5 {R41_MD5}).", flush=True)

# ── Pre-registered parameters ──
EVAL_SEEDS = list(range(700, 800))
CAL_SEEDS = list(range(800, 850))
EARLIER = set(range(50, 700))               # v3.5-v4.1 (50-699), v4.0c pilot (450-457, 460)
VARIANTS = ('L0', 'L1')
XS = (0, 100)
MASS_EDGES = np.array([0, 10, 14, 17, 20, 24, 35, 60])
N_TOYS = 16_000
FLOOR = 0.05
FLOOR_SENS = (0.02, 0.10)
TOY_SEED = 7261
N_BOOT = 200
BOOT_SEED = 41201
BOOT_CONDITIONS = (('L0', 0), ('L0', 100))
VAR_SIZE = 0.20
VARIATIONS = ('norm_up', 'norm_down', 'slope_up', 'slope_down', 'near_to_far', 'far_to_near')
REL_TOL = 1e-9
MAX_BOOT_FAIL = 10                          # at most 5% of the 200 replicates may fail the root search
ENV = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
           platform=platform.platform())
# v4.0c pilot, pilot_results.json (full precision)
PILOT_SEEDS, PILOT_CAL = list(range(450, 458)), 460
PILOT_UL = dict(single=0.00625376702876125, joint=0.005795755950340886, released=0.011956587310020552)
R_PILOT = PILOT_UL['joint'] / PILOT_UL['single']
G0B_SEEDS = list(range(500, 510))
C2_MARGIN = 0.05


def D(v):
    return round(float(v), 10)


# ── templates and the pilot's statistic (unchanged from pilot.py) ──
def mass_histograms(events, selected):
    """Weighted mass yields [near, far] x 7 bins. Near: |z_m - band centre| <= half-width + 2 sigma_z."""
    distance = np.abs(events['zm'][:, None] - endcap_sim.DISK_Z)
    near = np.any(distance <= endcap_sim.DISK_HW + 2 * events['sz'][:, None], axis=1)
    return np.array([np.histogram(1000 * events['m'][selected & c], bins=MASS_EDGES,
                                  weights=events['w'][selected & c])[0] for c in (near, ~near)])


def expected_limit(signal, background, toy_seed=TOY_SEED):
    """The pilot's median-background CLs-like crossing at 0.05 (copied unchanged from pilot.py)."""
    signal, background = np.asarray(signal, float).ravel(), np.asarray(background, float).ravel()
    if np.any(signal < 0) or np.any(background <= 0):
        raise ValueError('Invalid templates for the Poisson model')
    rng = np.random.default_rng(toy_seed)
    background_only = rng.poisson(background, size=(N_TOYS, len(background)))
    uniforms = rng.random((N_TOYS, len(background)))

    def objective(strength):
        weights = np.log1p(strength * signal / background)
        score = background_only @ weights
        median = np.median(score)
        spb = np.ceil(pdtrik(uniforms, background + strength * signal))
        numerator = np.mean(spb @ weights <= median + 1e-12)
        denominator = np.mean(score <= median + 1e-12)
        return numerator / denominator - 0.05

    return brentq(objective, 1e-6, 0.5, xtol=1e-5)


def safe_limit(s, b):
    """expected_limit, or None if Brent's method finds no 0.05 crossing in [1e-6, 0.5]."""
    try:
        return expected_limit(s, b)
    except ValueError:
        return None


def ul_pair(s, b, floor=FLOOR):
    """Single-spectrum and joint near/far UL from the same averaged templates.
    The single model sums the same floored near/far templates (pilot rule), so both see the
    same total expected background. A failed root search gives None (never a substitute value)."""
    bf = np.maximum(b, floor)
    return dict(single=safe_limit(s.sum(axis=0), bf.sum(axis=0)), joint=safe_limit(s, bf),
                b_raw_total=float(b.sum()), b_floored_total=float(bf.sum()))


def ratio(u):
    return None if u['single'] is None or u['joint'] is None else u['joint'] / u['single']


def vary(b, name):
    """Fixed shared background scenarios, applied one at a time to the raw averaged template
    before the floor (no profiling). b has shape (2 categories, 7 bins)."""
    if name == 'norm_up':
        return b * (1 + VAR_SIZE)
    if name == 'norm_down':
        return b * (1 - VAR_SIZE)
    if name in ('slope_up', 'slope_down'):
        c = 0.5 * (MASS_EDGES[:-1] + MASS_EDGES[1:])
        u = (c - 30.0) / 30.0                      # -1 ... +1 over 0-60 MeV
        f = 1 + (VAR_SIZE if name == 'slope_up' else -VAR_SIZE) * u   # >= 0.8 > 0
        out = b * f[None, :]
        return out * (b.sum(axis=1, keepdims=True) / np.where(out.sum(axis=1, keepdims=True) > 0,
                                                              out.sum(axis=1, keepdims=True), 1))
    if name == 'near_to_far':
        return np.array([b[0] * (1 - VAR_SIZE), b[1] + VAR_SIZE * b[0]])
    if name == 'far_to_near':
        return np.array([b[0] + VAR_SIZE * b[1], b[1] * (1 - VAR_SIZE)])
    raise KeyError(name)


# ── per-seed work ──
class StateError(RuntimeError):
    pass


def _arrays(ctx, v, x):
    if not set_state(v):
        raise StateError(f"worker {os.getpid()}: state mismatch, variant {v}")
    conv, sig, lc, ls, _, _, rem, _ = R35.tag_arrays('M', variant_ctx(ctx, v), x)
    tc = R35.trimmed(conv, rem)
    return tc, sig, lc, ls


def calibrate_seed(j, variants=VARIANTS, xs=XS):
    if not set_state('L0'):
        raise StateError('state mismatch before calibration')
    ctx = R33.make_context(j)                      # context always built under L0 (as in v4.1)
    out = dict(seed=j, t={})
    for v in variants:
        for x in xs:
            tc, sig, lc, ls = _arrays(ctx, v, x)
            out['t'][f'{v},{x}'] = R35.scan1(sig, tc, ls, lc)['t']
    FV_ok = state_ok(variants[-1])
    restore_ok = set_state('L0')
    out['state_ok'] = bool(FV_ok and restore_ok)
    return out


def template_seed(i, thresholds, variants=VARIANTS, xs=XS):
    if not set_state('L0'):
        raise StateError('state mismatch before templates')
    ctx = R33.make_context(i)
    out = dict(seed=i, identity_l0=bool(identity_l0(ctx)), cells={})
    for v in variants:
        for x in xs:
            tc, sig, lc, ls = _arrays(ctx, v, x)
            t = thresholds[f'{v},{x}']
            sc = mass_histograms(sig, sig['base'] & np.isfinite(ls) & (ls >= t))
            bc = mass_histograms(tc, tc['base'] & np.isfinite(lc) & (lc >= t))
            sa = mass_histograms(sig, sig['base'])
            ba = mass_histograms(tc, tc['base'])
            out['cells'][f'{v},{x}'] = dict(t=t, s_cut=sc.tolist(), b_cut=bc.tolist(), s_all=sa.tolist(),
                                            b_all=ba.tolist(),
                                            subset_ok=bool(np.all(sc <= sa + 1e-7) and np.all(bc <= ba + 1e-7)),
                                            finite=bool(np.all(np.isfinite(sc)) and np.all(np.isfinite(bc))))
            if not state_ok(v):
                raise StateError(f'state changed during seed {i}, variant {v}')
    set_state('L0')
    out['state_ok'] = True
    return out


def g0b_seed(i):
    """In-sample full-tag optimum of v4.1 (published rows): L0 and L1, arm M, x = 0 and 100."""
    set_state('L0')
    ctx = R33.make_context(i)
    res = {}
    for v in VARIANTS:
        for x in XS:
            tc, sig, lc, ls = _arrays(ctx, v, x)
            sf = R35.scan1(sig, tc, ls, lc)
            res[f'{v},{x}'] = dict(ul_full=sf['limit'], t_full=sf['t'], S_full=sf['S'], B_full=sf['B'])
    set_state('L0')
    return dict(seed=i, res=res)


def _task(a):
    kind, i, extra = a
    if kind == 'cal':
        return calibrate_seed(i, *extra) if extra else calibrate_seed(i)
    if kind == 'tpl':
        return template_seed(i, *extra)
    if kind == 'g0b':
        return g0b_seed(i)
    if kind == 'ul':
        s, b, floor = extra
        return ul_pair(np.array(s), np.array(b), floor)
    raise KeyError(kind)


def _pool():
    return mp.get_context('spawn').Pool(min(os.cpu_count() or 1, 8))


def pmap(tasks):
    try:
        with _pool() as p:
            return p.map(_task, tasks)
    except StateError as e:
        json.dump(dict(error=str(e)), open(os.path.join(_DIR, 'v41b_state_failure.json'), 'w'), indent=1)
        print(f'STATE FAILURE ({e}); run stopped.', flush=True)
        sys.exit(2)


def average(per_seed, key, cell, idx=None):
    rows = [r['cells'][cell][key] for r in per_seed]
    a = np.array(rows, float)
    return a.mean(axis=0) if idx is None else a[idx].mean(axis=0)


# ── gates ──
def g0_closure():
    """Reproduce the pilot: threshold from seed 460, templates from 450-457, three ULs."""
    cal = pmap([('cal', PILOT_CAL, (('L0',), (0,)))])[0]
    t = cal['t']['L0,0']
    tpl = pmap([('tpl', i, ({'L0,0': t}, ('L0',), (0,))) for i in PILOT_SEEDS])
    s, b = average(tpl, 's_cut', 'L0,0'), average(tpl, 'b_cut', 'L0,0')
    sa, ba = average(tpl, 's_all', 'L0,0'), average(tpl, 'b_all', 'L0,0')
    u = ul_pair(s, b)
    rel = expected_limit(sa, np.maximum(ba, FLOOR))
    got = dict(single=u['single'], joint=u['joint'], released=rel)
    dev = {k: abs(got[k] - PILOT_UL[k]) / PILOT_UL[k] for k in got}
    ok = t == 9.0 and all(d <= REL_TOL for d in dev.values()) and all(r['identity_l0'] for r in tpl)
    return dict(passed=bool(ok), threshold=t, values=got, reference=PILOT_UL,
                max_rel_deviation=max(dev.values()), rel_tol=REL_TOL)


def g0b_closure():
    ref = {}
    for r in csv.DictReader(open(os.path.join(_DIR, 'v41_prereg_per_seed.csv'))):
        if r['arm'] == 'M' and int(r['seed_i']) in G0B_SEEDS and r['variant'] in VARIANTS and int(r['x']) in XS:
            ref[(int(r['seed_i']), r['variant'], int(r['x']))] = r
    res = pmap([('g0b', i, None) for i in G0B_SEEDS])
    n, bad, maxdev = 0, 0, 0.0
    for o in res:
        for key, q in o['res'].items():
            v, x = key.split(',')
            r = ref[(o['seed'], v, int(x))]
            for a, b in (('ul_full', 'ul_full'), ('t_full', 't_full'), ('S_full', 'S_full'), ('B_full', 'B_full')):
                n += 1
                d = abs(float(q[a]) - float(r[b])) / max(abs(float(r[b])), 1e-300)
                maxdev = max(maxdev, d)
                bad += d > REL_TOL
    return dict(passed=bool(bad == 0 and n == len(G0B_SEEDS) * 4 * 4), n_values=n, n_mismatches=int(bad),
                max_rel_deviation=maxdev)


def g1_check(cal, tpl, thresholds, eval_seeds, cal_seeds):
    c = dict(
        seeds_disjoint=not (set(eval_seeds) & set(cal_seeds)) and not ((set(eval_seeds) | set(cal_seeds)) & EARLIER)
        if eval_seeds[0] >= 700 else not (set(eval_seeds) & set(cal_seeds)),
        thresholds_defined=all(t is not None and not np.isnan(t) for t in thresholds.values()),
        worker_state=all(r['state_ok'] for r in cal + tpl),
        identity_l0=all(r['identity_l0'] for r in tpl),
        subset=all(cell['subset_ok'] for r in tpl for cell in r['cells'].values()),
        finite=all(cell['finite'] for r in tpl for cell in r['cells'].values()),
        complete=sorted(r['seed'] for r in tpl) == sorted(eval_seeds)
        and all(len(r['cells']) == len(VARIANTS) * len(XS) for r in tpl))
    return dict(passed=all(c.values()), checks=c)


# ── analysis ──
def analyse(tpl, n_boot):
    res = dict(conditions={}, variations={}, floors={}, bootstrap={})
    jobs, keys = [], []
    for v in VARIANTS:
        for x in XS:
            cell = f'{v},{x}'
            s, b = average(tpl, 's_cut', cell), average(tpl, 'b_cut', cell)
            sa, ba = average(tpl, 's_all', cell), average(tpl, 'b_all', cell)
            jobs.append(('ul', None, (s.tolist(), b.tolist(), FLOOR))); keys.append(('cut', cell))
            jobs.append(('ul', None, (sa.tolist(), ba.tolist(), FLOOR))); keys.append(('released', cell))
            res['conditions'][cell] = dict(S_near=float(s[0].sum()), S_far=float(s[1].sum()),
                                           B_near_raw=float(b[0].sum()), B_far_raw=float(b[1].sum()),
                                           threshold=tpl[0]['cells'][cell]['t'])
            if cell == 'L0,0':
                for name in VARIATIONS:
                    jobs.append(('ul', None, (s.tolist(), vary(b, name).tolist(), FLOOR))); keys.append(('var', name))
                for fl in FLOOR_SENS:
                    jobs.append(('ul', None, (s.tolist(), b.tolist(), fl))); keys.append(('floor', fl))
    rng = np.random.default_rng(BOOT_SEED)
    n = len(tpl)
    boot_idx = [rng.integers(0, n, n) for _ in range(n_boot)]
    for v, x in BOOT_CONDITIONS:
        cell = f'{v},{x}'
        for k, idx in enumerate(boot_idx):
            s, b = average(tpl, 's_cut', cell, idx), average(tpl, 'b_cut', cell, idx)
            jobs.append(('ul', None, (s.tolist(), b.tolist(), FLOOR))); keys.append(('boot', cell, k))
    out = pmap(jobs)
    boots = {}
    for key, u in zip(keys, out):
        if key[0] == 'cut':
            c = res['conditions'][key[1]]
            c.update(UL_single=u['single'], UL_joint=u['joint'], R_cat=ratio(u),
                     B_raw_total=u['b_raw_total'], B_floored_total=u['b_floored_total'])
        elif key[0] == 'released':
            res['conditions'][key[1]].update(UL_joint_released=u['joint'], UL_single_released=u['single'])
        elif key[0] == 'var':
            res['variations'][key[1]] = dict(UL_single=u['single'], UL_joint=u['joint'], R_cat=ratio(u))
        elif key[0] == 'floor':
            res['floors'][str(key[1])] = dict(UL_single=u['single'], UL_joint=u['joint'], R_cat=ratio(u),
                                              B_floored_total=u['b_floored_total'])
        else:
            boots.setdefault(key[1], []).append(ratio(u))
    for cell, r in boots.items():
        ok = np.array([t for t in r if t is not None])
        n_fail = len(r) - len(ok)
        usable = n_fail <= MAX_BOOT_FAIL and len(ok) > 1
        res['bootstrap'][cell] = dict(n=len(r), n_failed=n_fail,
                                      lo95=float(np.percentile(ok, 2.5)) if usable else None,
                                      hi95=float(np.percentile(ok, 97.5)) if usable else None,
                                      sd=float(ok.std(ddof=1)) if usable else None, draws=r)
    for cell, c in res['conditions'].items():
        c['R_released'] = None if c['UL_joint_released'] is None or c['UL_joint'] is None \
            else c['UL_joint_released'] / c['UL_joint']
    return res


PREDICTIONS = [
    ('C1', 'Core (primary)', 'The joint near/far fit gives a lower expected limit than the single spectrum',
     'R_cat(L0, x = 0) < 1 and its paired-bootstrap 95% upper bound < 1'),
    ('C2', 'Core', 'The size of the pilot gain replicates', f'|R_cat(L0, x = 0) - R_pilot| < {C2_MARGIN}'),
    ('C3', 'Core', 'The gain survives each shared background variation', 'R_cat(L0, x = 0) < 1 in all six fixed scenarios'),
    ('C4', 'Core', 'The gain survives a non-zero overlay', 'R_cat(L0, x = 100) < 1'),
    ('S1', 'Secondary', 'The category gain is smaller without the longitudinal term', 'R_cat(L1, x = 0) > R_cat(L0, x = 0)'),
    ('S2', 'Secondary', 'The overlay gain is resolved', 'paired-bootstrap 95% upper bound of R_cat(L0, x = 100) < 1'),
    ('D1', 'Diagnostic', 'Releasing the full-tag cut weakens the joint limit (pilot direction)',
     'UL_joint(released)/UL_joint(cut) > 1 (L0, x = 0)'),
]


def evaluate(res, gates_ok):
    out = []
    C = res['conditions'] if res else {}
    for pid, tier, desc, crit in PREDICTIONS:
        p = dict(id=pid, tier=tier, description=desc, criterion=crit)
        if not gates_ok:
            p.update(value=None, status='NOT EVALUATED'); out.append(p); continue
        try:
            val, ok = _eval_one(pid, res, C)
        except TypeError:                       # a None from a failed root search
            p.update(value=None, status='NOT EVALUABLE'); out.append(p); continue
        p.update(value=val, status='CONFIRMED' if ok else 'REFUTED')
        out.append(p)
    return out


def _eval_one(pid, res, C):
    R = lambda cell: D(C[cell]['R_cat'])
    if pid == 'C1':
        r0, hi = R('L0,0'), D(res['bootstrap']['L0,0']['hi95']); return [r0, hi], r0 < 1 and hi < 1
    if pid == 'C2':
        r0 = R('L0,0'); d = D(abs(r0 - R_PILOT)); return [r0, D(R_PILOT), d], d < C2_MARGIN
    if pid == 'C3':
        val = [D(res['variations'][n]['R_cat']) for n in VARIATIONS]; return val, all(t < 1 for t in val)
    if pid == 'C4':
        r0x = R('L0,100'); return r0x, r0x < 1
    if pid == 'S1':
        r1, r0 = R('L1,0'), R('L0,0'); return [r1, r0], r1 > r0
    if pid == 'S2':
        r0x, hi = R('L0,100'), D(res['bootstrap']['L0,100']['hi95']); return [r0x, hi], hi < 1
    if pid == 'D1':
        v = D(C['L0,0']['R_released']); return v, v > 1
    raise KeyError(pid)


def verdict(gates, preds):
    if not all(g['passed'] for g in gates.values()):
        return 'NOT EVALUATED (gate failure)'
    st = {p['id']: p['status'] for p in preds}
    if any(st[c] == 'NOT EVALUABLE' for c in ('C1', 'C2', 'C3', 'C4')):
        return 'INDETERMINATE'
    if st['C1'] != 'CONFIRMED':
        return 'NOT SUPPORTED'
    if all(st[c] == 'CONFIRMED' for c in ('C2', 'C3', 'C4')):
        return 'SUPPORTED'
    return 'PARTIAL'


def write_outputs(tpl, res, preds, verd, gates, runtime):
    with open(os.path.join(_DIR, 'v41b_prereg_templates.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seed', 'variant', 'x', 'threshold', 'quantity', 'category'] + [f'bin{k}' for k in range(7)])
        for r in sorted(tpl, key=lambda r: r['seed']):
            for cell, c in r['cells'].items():
                v, x = cell.split(',')
                for q in ('s_cut', 'b_cut', 's_all', 'b_all'):
                    for k, cat in enumerate(('near', 'far')):
                        w.writerow([r['seed'], v, x, c['t'], q, cat] + [repr(float(t)) for t in c[q][k]])
    with open(os.path.join(_DIR, 'v41b_prereg_prediction_scorecard.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['ID', 'Tier', 'Description', 'Criterion', 'Value', 'Status'])
        for p in preds:
            w.writerow([p['id'], p['tier'], p['description'], p['criterion'], json.dumps(p['value']), p['status']])
        w.writerow(['OVERALL', '', 'Overall verdict', '', '', verd])
    json.dump(dict(config=dict(eval_seeds=[EVAL_SEEDS[0], EVAL_SEEDS[-1]], cal_seeds=[CAL_SEEDS[0], CAL_SEEDS[-1]],
                               variants=VARIANTS, xs=XS, mass_edges=MASS_EDGES.tolist(), floor=FLOOR,
                               n_toys=N_TOYS, toy_seed=TOY_SEED, n_boot=N_BOOT, boot_seed=BOOT_SEED,
                               var_size=VAR_SIZE, r_pilot=R_PILOT, prereg_doi='10.5281/zenodo.25436040'),
                   gates=gates, analysis=res, predictions=preds, overall_verdict=verd, runtime_s=runtime,
                   environment=ENV),
              open(os.path.join(_DIR, 'v41b_prereg_results.json'), 'w'), indent=1)


def closures():
    g0 = g0_closure()
    print(f"G0 (pilot reproduction): {'PASS' if g0['passed'] else 'FAIL'}; max rel dev {g0['max_rel_deviation']:.1e}",
          flush=True)
    g0b = g0b_closure()
    print(f"G0b (v4.1 rows, {g0b['n_values']} values): {'PASS' if g0b['passed'] else 'FAIL'}; "
          f"mismatches {g0b['n_mismatches']}", flush=True)
    return g0, g0b


def run(eval_seeds, cal_seeds, n_boot, closure_file):
    t0 = time.time()
    g0, g0b = closures()
    json.dump(dict(g0=g0, g0b=g0b, runtime_s=round(time.time() - t0, 1), environment=ENV),
              open(os.path.join(_DIR, closure_file), 'w'), indent=1)
    if not (g0['passed'] and g0b['passed']):
        print('Closure failed: no calibration or evaluation seed is run. Verdict NOT EVALUATED (gate failure).',
              flush=True)
        sys.exit(2)
    cal = pmap([('cal', j, None) for j in cal_seeds])
    # scan1 returns None for "no lambda threshold"; it is ordered as -inf (accept every candidate)
    thresholds = {f'{v},{x}': float(statistics.median_low([-np.inf if c['t'][f'{v},{x}'] is None
                                                            else c['t'][f'{v},{x}'] for c in cal]))
                  for v in VARIANTS for x in XS}
    print(f"Calibrated full-tag thresholds (median_low over {len(cal_seeds)} seeds): {thresholds}", flush=True)
    tpl = pmap([('tpl', i, (thresholds,)) for i in eval_seeds])
    g1 = g1_check(cal, tpl, thresholds, eval_seeds, cal_seeds)
    gates = dict(g0=g0, g0b=g0b, g1=g1)
    res = analyse(tpl, n_boot) if all(g['passed'] for g in gates.values()) else None
    if res:
        res['thresholds'] = thresholds
        res['calibration_t'] = {c['seed']: c['t'] for c in cal}
    preds = evaluate(res, res is not None)
    verd = verdict(gates, preds)
    return tpl, res, preds, verd, gates, round(time.time() - t0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--closure', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.closure:
        t0 = time.time()
        g0, g0b = closures()
        json.dump(dict(g0=g0, g0b=g0b, runtime_s=round(time.time() - t0, 1), environment=ENV),
                  open(os.path.join(_DIR, 'v41b_prefreeze_closure.json'), 'w'), indent=1)
        print(f"Closure done; {time.time() - t0:.1f} s", flush=True)
        return
    if a.smoke:
        tpl, res, preds, verd, gates, rt = run([0, 1, 2, 3], [4, 5], 2, 'v41b_smoke_closure.json')
        ok = all(g['passed'] for g in gates.values() if g is not gates['g1']) and \
            all(v for k, v in gates['g1']['checks'].items() if k != 'seeds_disjoint') and res is not None
        os.remove(os.path.join(_DIR, 'v41b_smoke_closure.json'))
        print(f"Smoke test (seeds 0-3, calibration 4-5, 2 bootstrap draws; {rt:.0f} s): {'PASS' if ok else 'FAIL'}",
              flush=True)
        return
    tpl, res, preds, verd, gates, rt = run(EVAL_SEEDS, CAL_SEEDS, N_BOOT, 'v41b_registered_closure.json')
    write_outputs(tpl, res, preds, verd, gates, rt)
    print(f"Verdict {verd}; {rt:.0f} s", flush=True)


if __name__ == '__main__':
    main()
