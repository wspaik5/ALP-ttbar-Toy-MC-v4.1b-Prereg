# ALP-ttbar Toy MC v4.1b — Pre-Registration

**Near/Far Material Categories in a Joint Dielectron Mass Fit in a Simplified LHCb VELO Geometry (Follow-up of the v4.0c Pilot)**

- DOI: [10.5281/zenodo.25436040](https://doi.org/10.5281/zenodo.25436040)
- Follows: v4.0c exploratory pilot [10.5281/zenodo.25236454](https://doi.org/10.5281/zenodo.25236454); v4.1 post-registration [10.5281/zenodo.25388157](https://doi.org/10.5281/zenodo.25388157)
- Date: 2026-12-20
- Author: Won Shik Paik (Independent Researcher, Auckland, New Zealand)

A toy Monte Carlo study of a displaced 17 MeV ALP → e⁺e⁻ in tt̄, not a detector simulation.

## Question

The v4.0c pilot found that fitting the dielectron mass separately for candidates near and far from material, after the full-tag cut, lowered the expected-limit indicator by 7.3% relative to a single spectrum (eight seeds, one setting, fixed templates, no interval). Does this hold on new seeds, with the cut fixed on calibration seeds, under shared background variations, at a non-zero overlay, and with a paired bootstrap interval?

## Notation

| Symbol | Meaning |
|---|---|
| near, far | reconstructed z within band half-width + 2σ_z of a material-band centre, or not |
| single, joint | one summed mass spectrum (7 bins); near and far fitted together (2 × 7 bins) |
| UL | the pilot's expected-limit indicator (lower is better); not an analysis limit |
| R_cat | UL_joint / UL_single for the same candidates; below 1 the categories help |
| R_pilot | 0.9267623696 (v4.0c, full precision) |
| L0, L1 | v4.1 fit-term variants: as published; longitudinal term removed |

## Design

| Item | Value |
|---|---|
| Seeds | evaluation 700–799 (100, new), calibration 800–849 (50, new); excluded 50–699 |
| Cells | L0 and L1 × overlay x = 0 and 100; arm M; A1 VELO geometry |
| Full-tag cut | per cell, lower median of the v3.5 scan optimum over the 50 calibration seeds; the same events and cut for single and joint |
| Statistic | unchanged from the pilot: mass bins 0, 10, 14, 17, 20, 24, 35, 60 MeV; floor 0.05 per bin (the single model sums the same floored near/far templates); 16,000 toys, toy seed 7261 |
| Bootstrap | paired: 200 replicates of 100 seed indices (seed 41201), the same indices for single and joint; 2.5–97.5 percentiles; (L0, x = 0) and (L0, x = 100) |
| Background scenarios | fixed, one at a time, before the floor, not profiled: norm ×1.2 / ×0.8; mass slope ±20% (category totals kept); 20% near→far and far→near migration (total kept) |

## Predictions

| ID | Tier | Criterion |
|---|---|---|
| C1 | Core (primary) | R_cat(L0, x = 0) < 1 and its bootstrap 95% upper bound < 1 |
| C2 | Core | \|R_cat(L0, x = 0) − R_pilot\| < 0.05 |
| C3 | Core | R_cat(L0, x = 0) < 1 in all six background scenarios |
| C4 | Core | R_cat(L0, x = 100) < 1 |
| S1 | Secondary | R_cat(L1, x = 0) > R_cat(L0, x = 0) |
| S2 | Secondary | bootstrap 95% upper bound of R_cat(L0, x = 100) < 1 |
| D1 | Diagnostic | UL_joint(released cut) / UL_joint(cut) > 1 (L0, x = 0) |

**Verdict:** NOT EVALUATED if a gate fails; INDETERMINATE if any of C1–C4 is NOT EVALUABLE; NOT SUPPORTED if C1 is refuted (whatever C2–C4 show); SUPPORTED if C1–C4 are confirmed; PARTIAL otherwise. Values are rounded to 10 decimals; a value equal to a margin is REFUTED.

## Failure handling

- If G0 or G0b fails, the runner stops before any calibration or evaluation seed is generated (exit code 2).
- If Brent's method finds no 0.05 crossing, that UL is recorded as missing (no substitute value); predictions that need it are NOT EVALUABLE. A bootstrap interval is used only if at most 10 of the 200 replicates fail.
- 200 bootstrap replicates are set by run time (~6 s per pair of fits); the 97.5 percentile carries its own Monte Carlo error.

## Pre-freeze checks

- **G0:** the pilot is reproduced exactly from its published seeds (UL single 0.00625376702876125, joint 0.005795755950340886, released 0.011956587310020552; relative deviation 0).
- **G0b:** 160 published v4.1 values (seeds 500–509, L0/L1, x = 0/100) reproduced, 0 mismatches.
- **Smoke test** (unregistered seeds 0–5): PASS. **Logic tests:** 45 passed, 0 failed.
- Environment at freeze: Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1 (Linux); recorded in the closure and results files.
- Seeds 700–849 have not been run.

## Reproduce

```
python run_v41b_prereg.py --closure   # G0 + G0b (~30 s)
python run_v41b_prereg.py --smoke     # pass/fail only (~2 min)
python logic_tests_v41b.py
python run_v41b_prereg.py             # registered run (after publication), ~25 min on 2 cores
```

Requires Python 3, NumPy, SciPy, Matplotlib and ReportLab. The frozen modules and every upstream runner are MD5-verified at start-up. The registered run writes its G0 record to `v41b_registered_closure.json` and never overwrites `v41b_prefreeze_closure.json`.

## Future directions

v4.2 (VELO-like σ_z scan, then the field-free region; the category ratio reported at each σ_z) → a resolution-aware longitudinal term → later candidates, not scheduled: π⁰ Dalitz pairs as a second background class, and a two-dimensional geometry with transverse flight distance. Full tracking covariance and detector-level reconstruction are outside the scope of this series.

## License

Code: MIT. Text and figures: CC BY 4.0.
