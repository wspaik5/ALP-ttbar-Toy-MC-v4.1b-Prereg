#!/usr/bin/env python3
"""Logic tests for run_v41b_prereg.py: decision rules, background scenarios, floor rule, seeds.
Uses synthetic inputs only; no registered seed is generated."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_v41b_prereg as R

N = [0, 0]


def check(name, ok):
    N[0 if ok else 1] += 1
    print(('PASS  ' if ok else 'FAIL  ') + name)


def res_with(r00=0.93, r0x=0.95, r10=0.98, hi00=0.97, hi0x=0.99, var=None, rel=1.9):
    C = {'L0,0': dict(R_cat=r00, R_released=rel), 'L0,100': dict(R_cat=r0x, R_released=rel),
         'L1,0': dict(R_cat=r10, R_released=rel), 'L1,100': dict(R_cat=0.99, R_released=rel)}
    return dict(conditions=C, variations={n: dict(R_cat=(var or {}).get(n, 0.95)) for n in R.VARIATIONS},
                bootstrap={'L0,0': dict(hi95=hi00), 'L0,100': dict(hi95=hi0x)})


def st(res, gates_ok=True):
    return {p['id']: p['status'] for p in R.evaluate(res, gates_ok)}


G_OK = dict(g0=dict(passed=True), g0b=dict(passed=True), g1=dict(passed=True))

# seeds
check('evaluation seeds 700-799 (100)', R.EVAL_SEEDS == list(range(700, 800)))
check('calibration seeds 800-849 (50)', R.CAL_SEEDS == list(range(800, 850)))
check('registered seeds disjoint from earlier 50-699', not ((set(R.EVAL_SEEDS) | set(R.CAL_SEEDS)) & R.EARLIER))
check('pilot seeds 450-457, 460 are in the excluded set', set(R.PILOT_SEEDS) | {R.PILOT_CAL} <= R.EARLIER)
check('evaluation and calibration disjoint', not (set(R.EVAL_SEEDS) & set(R.CAL_SEEDS)))
check('pilot reference ratio from full-precision values', abs(R.R_PILOT - 0.005795755950340886 / 0.00625376702876125) < 1e-15)

# background scenarios
rng = np.random.default_rng(3)
b = rng.uniform(0.0, 0.4, (2, 7)); b[0, 2] = 0.0
for n in R.VARIATIONS:
    v = R.vary(b, n)
    check(f'{n}: no negative bin', np.all(v >= 0))
for n in ('slope_up', 'slope_down', 'near_to_far', 'far_to_near'):
    check(f'{n}: total background conserved', abs(R.vary(b, n).sum() - b.sum()) < 1e-12)
for n in ('slope_up', 'slope_down'):
    check(f'{n}: each category total conserved', np.allclose(R.vary(b, n).sum(axis=1), b.sum(axis=1)))
check('norm_up is x1.2 in both categories', np.allclose(R.vary(b, 'norm_up'), 1.2 * b))
check('norm_down is x0.8 in both categories', np.allclose(R.vary(b, 'norm_down'), 0.8 * b))
check('near_to_far moves 20% of near into far per bin',
      np.allclose(R.vary(b, 'near_to_far'), [0.8 * b[0], b[1] + 0.2 * b[0]]))
check('slope_up raises high-mass bins relative to low-mass bins',
      (R.vary(b, 'slope_up')[1, -1] / b[1, -1]) > (R.vary(b, 'slope_up')[1, 0] / b[1, 0]))

# floor rule: the single model uses the sum of the same floored near/far templates
bf = np.maximum(b, R.FLOOR)
check('floored joint and single totals equal by construction', abs(bf.sum() - bf.sum(axis=0).sum()) < 1e-12)

# decision rules
check('all confirmed -> SUPPORTED', R.verdict(G_OK, R.evaluate(res_with(), True)) == 'SUPPORTED')
s = st(res_with(hi00=1.0))
check('C1 refuted when bootstrap upper bound equals 1', s['C1'] == 'REFUTED')
check('C1 refuted when point value >= 1', st(res_with(r00=1.0, hi00=0.99))['C1'] == 'REFUTED')
check('C1 refuted -> NOT SUPPORTED even if C2-C4 confirmed',
      R.verdict(G_OK, R.evaluate(res_with(hi00=1.01), True)) == 'NOT SUPPORTED')
check('C2 refuted at |R - R_pilot| equal to the margin (10-decimal rounding)',
      st(res_with(r00=R.D(R.R_PILOT) + 0.05))['C2'] == 'REFUTED')
check('C2 confirmed just inside the margin', st(res_with(r00=R.R_PILOT + 0.0499))['C2'] == 'CONFIRMED')
check('C3 refuted if one scenario gives R_cat = 1', st(res_with(var={'slope_up': 1.0}))['C3'] == 'REFUTED')
check('C4 refuted at R_cat(x=100) = 1', st(res_with(r0x=1.0))['C4'] == 'REFUTED')
check('C1 confirmed, C4 refuted -> PARTIAL', R.verdict(G_OK, R.evaluate(res_with(r0x=1.02, hi0x=1.05), True)) == 'PARTIAL')
check('S1 refuted when L1 ratio equals L0 ratio', st(res_with(r10=0.93))['S1'] == 'REFUTED')
check('S2 refuted when x=100 upper bound >= 1', st(res_with(hi0x=1.0))['S2'] == 'REFUTED')
check('D1 refuted when released/cut equals 1', st(res_with(rel=1.0))['D1'] == 'REFUTED')
r = res_with(); r['conditions']['L0,100']['R_cat'] = None
s_ = st(r)
check('failed root search at x=100 -> C4 and S2 NOT EVALUABLE, C1 still evaluated',
      s_['C4'] == 'NOT EVALUABLE' and s_['S2'] == 'NOT EVALUABLE' and s_['C1'] == 'CONFIRMED')
check('a core prediction NOT EVALUABLE -> verdict INDETERMINATE', R.verdict(G_OK, R.evaluate(r, True)) == 'INDETERMINATE')
r = res_with(); r['bootstrap']['L0,0']['hi95'] = None
check('unusable bootstrap (too many failed replicates) -> C1 NOT EVALUABLE', st(r)['C1'] == 'NOT EVALUABLE')
check('at most 10 of 200 bootstrap replicates may fail', R.MAX_BOOT_FAIL == 10 and R.N_BOOT == 200)
check('ratio is None when either UL is None', R.ratio(dict(single=None, joint=0.1)) is None and
      R.ratio(dict(single=0.2, joint=0.1)) == 0.5)
check('environment versions recorded', all(k in R.ENV for k in ('python', 'numpy', 'scipy')))
_calls = []
_orig = (R.closures, R.pmap, R.json.dump)
R.closures = lambda: (dict(passed=False, max_rel_deviation=1.0), dict(passed=True))
R.pmap = lambda tasks: _calls.append(tasks) or []
R.json.dump = lambda *a, **k: None
try:
    R.run([0], [1], 1, 'unused.json'); stopped = False
except SystemExit as e:
    stopped = e.code == 2
R.closures, R.pmap, R.json.dump = _orig
if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(R.__file__)), 'unused.json')):
    os.remove(os.path.join(os.path.dirname(os.path.abspath(R.__file__)), 'unused.json'))
check('closure failure stops the run before any calibration or evaluation seed', stopped and not _calls)
P = R.evaluate(None, False)
check('gate failure -> every prediction NOT EVALUATED', all(p['status'] == 'NOT EVALUATED' for p in P))
check('gate failure -> verdict NOT EVALUATED',
      R.verdict(dict(G_OK, g0=dict(passed=False)), P).startswith('NOT EVALUATED'))

# statistic unchanged from the pilot
try:
    R.expected_limit(np.ones(3), np.array([1.0, 0.0, 1.0])); ok = False
except ValueError:
    ok = True
check('expected_limit raises ValueError on a non-positive background', ok)

print(f"\n{N[0]} passed, {N[1]} failed")
