#!/usr/bin/env python3
"""v4.1b Pre-Registration PDF generator. Reads only published inputs (v4.0c pilot results), the
pre-freeze closure (G0, G0b), the smoke log and the logic-test output. No quantity of a registered
seed (700-849) is read; none exists at freeze."""
import os, io, json, re, hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                HRFlowable, KeepTogether, Image as RLImage)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.pdfmetrics import registerFontFamily

_DIR = os.path.dirname(os.path.abspath(__file__))
DOI = '10.5281/zenodo.25436040'
V41_POST = '10.5281/zenodo.25388157'
V41_PRE = '10.5281/zenodo.25194501'
V40C = '10.5281/zenodo.25236454'
V40B_POST = '10.5281/zenodo.25177633'
V40_POST = '10.5281/zenodo.25116853'
DATE = '2026-12-20'
AUTHOR = 'Won Shik Paik'

PILOT = json.load(open(os.path.join(_DIR, 'v40c_pilot_results.json')))
CLO = json.load(open(os.path.join(_DIR, 'v41b_prefreeze_closure.json')))
SMOKE = open(os.path.join(_DIR, 'smoke_run.log')).read()
LT = re.search(r'(\d+) passed, (\d+) failed', open(os.path.join(_DIR, 'logic_tests_v41b_output.txt')).read())
RMD5 = hashlib.md5(open(os.path.join(_DIR, 'run_v41b_prereg.py'), 'rb').read()).hexdigest()
PC = PILOT['comparisons']
UL1, UL2, ULR = PC['one_full_cut']['expected_ul'], PC['two_full_cut']['expected_ul'], PC['two_no_full_cut']['expected_ul']
RP = UL2 / UL1
SPIL = np.array(PC['two_full_cut']['signal']); BPIL = np.array(PC['two_full_cut']['background_raw'])
# ── styles (as v4.0) ──
for name, path in [('DejaVu', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),
                   ('DejaVu-Bold', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'),
                   ('DejaVu-Italic', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf'),
                   ('DejaVu-BoldItalic', '/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf')]:
    pdfmetrics.registerFont(TTFont(name, path))
registerFontFamily('DejaVu', normal='DejaVu', bold='DejaVu-Bold', italic='DejaVu-Italic', boldItalic='DejaVu-BoldItalic')
FONT, FONTB, FONTI = 'DejaVu', 'DejaVu-Bold', 'DejaVu-Italic'
BLUE = HexColor('#2c5f8a'); GREY = HexColor('#888888'); LTGREY = HexColor('#dddddd')
WHITE = HexColor('#ffffff'); LTYELLOW = HexColor('#fff8e1'); LTGREEN = HexColor('#e8f5e9')
sTitle = ParagraphStyle('T', fontName=FONTB, fontSize=16, leading=20, textColor=BLUE, alignment=TA_CENTER, spaceAfter=4*mm)
sSub = ParagraphStyle('S', fontName=FONT, fontSize=10, leading=13, textColor=GREY, alignment=TA_CENTER, spaceAfter=6*mm)
sSubMain = ParagraphStyle('SM', parent=sSub, fontSize=11, textColor=BLUE)
sH1 = ParagraphStyle('H1', fontName=FONTB, fontSize=13, leading=16, textColor=BLUE, spaceBefore=7*mm, spaceAfter=3*mm, keepWithNext=1)
sH2 = ParagraphStyle('H2', fontName=FONTB, fontSize=11, leading=14, textColor=BLUE, spaceBefore=4*mm, spaceAfter=2*mm, keepWithNext=1)
sBody = ParagraphStyle('B', fontName=FONT, fontSize=9, leading=12, alignment=TA_JUSTIFY, spaceAfter=2*mm)
sBullet = ParagraphStyle('Bu', parent=sBody, leftIndent=6*mm, firstLineIndent=-3*mm, spaceAfter=1.5*mm)
sCap = ParagraphStyle('C', fontName=FONTI, fontSize=8, leading=10, textColor=GREY, spaceAfter=3*mm, alignment=TA_JUSTIFY)
sFoot = ParagraphStyle('F', fontName=FONTI, fontSize=7.5, leading=10, textColor=GREY, alignment=TA_CENTER, spaceBefore=3*mm)
sBox = ParagraphStyle('Bx', parent=sBody, backColor=LTYELLOW, borderPadding=4, spaceBefore=2*mm, spaceAfter=4*mm)
sGreen = ParagraphStyle('G', parent=sBody, backColor=LTGREEN, borderPadding=4, spaceBefore=2*mm, spaceAfter=4*mm)
sTH = ParagraphStyle('TH', fontName=FONTB, fontSize=8, leading=10, textColor=WHITE)
sTD = ParagraphStyle('TD', fontName=FONT, fontSize=8, leading=10, alignment=TA_CENTER)
sTDL = ParagraphStyle('TDL', fontName=FONT, fontSize=8, leading=10, alignment=TA_LEFT)
sTDB = ParagraphStyle('TDB', fontName=FONTB, fontSize=8, leading=10, alignment=TA_CENTER)
lp, ffit, epss = "λ<sub>pos</sub>", "f<sub>fit</sub>", "ε*"
ULf, UL2, ell = "UL<sub>full</sub>", "UL<sub>2s</sub>", "ℓ"
t1ho, rhoho, ffho, e1ho = "t<sub>1</sub><super>ho</super>", "ρ<super>ho</super>", "f<sub>fit</sub><super>ho</super>", "ε<sub>1</sub><super>ho</super>"
X0 = "X/X<sub>0</sub>"
nb, nf = "N<sub>conv</sub>", "N<sub>fit</sub>"


def P(t, s=sBody):
    return Paragraph(t, s)


def H(c):
    return [P(x, sTH) for x in c]


def table(h, rows, w):
    t = Table([h] + rows, colWidths=w, repeatRows=1)
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), BLUE), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                           ('GRID', (0, 0), (-1, -1), 0.4, LTGREY),
                           ('ROWBACKGROUNDS', (0, 1), (-1, -1), [WHITE, HexColor('#f7f9fc')]),
                           ('TOPPADDING', (0, 0), (-1, -1), 2), ('BOTTOMPADDING', (0, 0), (-1, -1), 2)]))
    return t


def pc(v, d=2):
    return f"{(v - 1) * 100:+.{d}f}%"


XS = [0, 25, 50, 100, 200, 400]
sRUL = "R<sub>UL</sub>"

UL1, UL2, ULR = PC['one_full_cut']['expected_ul'], PC['two_full_cut']['expected_ul'], PC['two_no_full_cut']['expected_ul']
Rc = "R<sub>cat</sub>"
ULs, ULj = "UL<sub>single</sub>", "UL<sub>joint</sub>"
sz = "σ<sub>z</sub>"
C1c, C2c = '#257de0', '#f47230'


def fig():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), dpi=200)
    edges = np.array(PILOT['mass_bin_edges_mev']); w = np.diff(edges); x0 = edges[:-1]
    for a, T, lab in ((ax[0], SPIL, 'signal (weighted)'), (ax[1], BPIL, 'conversion background (weighted, before floor)')):
        a.bar(x0, T[0] / w, width=w * 0.96, align='edge', color=C1c, label='near material')
        a.bar(x0, T[1] / w, width=w * 0.96, align='edge', bottom=T[0] / w, color=C2c, label='far from material')
        a.set_xlim(0, 60); a.set_xlabel('dielectron mass (MeV)', fontsize=7)
        a.set_ylabel('yield per MeV', fontsize=7); a.tick_params(labelsize=6)
        a.set_title(f'({"ab"[ax.tolist().index(a)]}) {lab}', fontsize=7.5, loc='left')
        a.legend(fontsize=5.5, frameon=False, loc='upper right')
        for s in ('top', 'right'):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    bb = io.BytesIO(); fig.savefig(bb, format='png'); plt.close(fig); bb.seek(0)
    return bb


OUT = os.path.join(_DIR, 'ALP-ttbar_Toy-MC_v4.1b_Pre-Registration_Near-Far-Material-Categories-in-Joint-Dielectron-'
                   f'Mass-Fit-in-Simplified-LHCb-VELO-Geometry-Follow-up-of-v4.0c-Pilot_{DATE}.pdf')
doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=20*mm, rightMargin=20*mm, topMargin=18*mm, bottomMargin=18*mm,
                        title='ALP-ttbar Toy MC v4.1b Pre-Registration', author=AUTHOR)
S = []
S.append(P("ALP → e<super>+</super>e<super>−</super> Toy MC v4.1b — Pre-Registration", sTitle))
S.append(P("Near/Far Material Categories in a Joint Dielectron Mass Fit in a Simplified LHCb VELO Geometry "
           "(Follow-up of the v4.0c Pilot)", sSubMain))
S.append(P(f"{AUTHOR} (Independent Researcher, Auckland, New Zealand)&nbsp;&nbsp;|&nbsp;&nbsp;DOI: {DOI}"
           f"&nbsp;&nbsp;|&nbsp;&nbsp;{DATE}<br/>Follows: v4.0c pilot, DOI {V40C}; v4.1 post-registration, DOI {V41_POST}",
           sSub))
S.append(HRFlowable(width="100%", thickness=0.5, color=GREY)); S.append(Spacer(1, 4*mm))

g0, g0b = CLO['g0'], CLO['g0b']
S.append(P("1. Abstract", sH1))
S.append(P(
    f"The exploratory v4.0c pilot (DOI {V40C}) split the candidates that pass the full material-tag cut into those near "
    f"and far from detector material and fitted the dielectron mass in both categories jointly. On eight seeds of one "
    f"setting, with fixed templates and no sampling interval, the expected-limit indicator was {(1 - RP) * 100:.1f}% "
    f"lower than for a single mass spectrum ({UL2:.6f} against {UL1:.6f}). v4.1b tests whether this gain holds on 100 new "
    f"seeds (700–799; calibration 800–849), with the full-tag cut fixed on calibration seeds, under six fixed shared "
    f"background variations, at a non-zero overlay, and with a paired bootstrap interval. The category rule, the mass "
    f"bins and the statistic are those of the pilot, unchanged; the pilot is reproduced exactly before any new seed is "
    f"run. The v4.1 fit-term variant L1 (no longitudinal term), which removed the background after the cut in v4.1, is "
    f"run alongside the baseline L0. The primary prediction is that the joint fit gives a lower expected limit, with "
    f"the 95% upper bound of the ratio below 1."))
S.append(P(
    f"<b>Pre-freeze status.</b> G0 reproduced the three pilot values with maximum relative deviation "
    f"{g0['max_rel_deviation']:g}; G0b reproduced {g0b['n_values']} published v4.1 values with {g0b['n_mismatches']} "
    f"mismatches; smoke test {'PASS' if 'PASS' in SMOKE else 'FAIL'}; logic tests {LT.group(1)} passed, {LT.group(2)} failed. "
    f"Seeds 700–849 have not been run.", sGreen))

S.append(P("Notation", sH2))
nt = [["near, far", f"candidate category: near if the reconstructed z lies within the band half-width + 2{sz} of any "
                    f"material-band centre; far otherwise"],
      ["single, joint", "mass fit of one summed spectrum (7 bins); simultaneous fit of the near and far spectra (2 × 7 bins)"],
      ["UL", "the pilot's expected-limit indicator: a dimensionless multiplier on the toy signal normalisation (lower is "
             "better); not an analysis limit"],
      [Rc, f"{ULj}/{ULs} for the same selected candidates; below 1 the categories help"],
      ["R<sub>pilot</sub>", f"{RP:.10f} = {UL2!r}/{UL1!r} (v4.0c, full precision)"],
      ["L0, L1", "v4.1 fit-term variants: as published; longitudinal term Δχ²<sub>L</sub> removed"],
      ["x", "pile-up overlay strength of the toy (0 or 100 here)"],
      ["t", "full-tag threshold λ ≥ t, fixed on calibration seeds for each (variant, x)"],
      ["floor", "minimum expected background per bin (0.05), applied before both fits"]]
S.append(table(H(["Symbol", "Meaning"]), [[P(a, sTDB), P(b, sTDL)] for a, b in nt], [30*mm, 140*mm]))

S.append(P("2. Background and Question", sH1))
S.append(P(
    "Rare-decay measurements often keep candidates of different background level in separate categories and fit them "
    "together, instead of keeping only the cleanest ones; the LHCb B → μ<super>+</super>μ<super>−</super> analyses are an "
    "example [L2], and the strategy is described for a general audience by E. Smith [S1]. In this toy the natural "
    "category is the distance of the vertex to material: conversions sit at the material bands, while ALP decays are "
    "spread along the line of flight. The full-tag cut already uses this distance, so the question is whether the "
    "candidates that survive it still carry useful information about where they are."))
S.append(P(
    f"In the pilot the selected signal was {SPIL[0].sum():.1f} near and {SPIL[1].sum():.1f} far (weighted), the raw "
    f"background {BPIL[0].sum():.3f} near and {BPIL[1].sum():.3f} far; the categories therefore mix signal and background "
    f"differently even though the selected sample is the same (Figure 1). v4.1 then showed that removing the "
    f"longitudinal term (L1) leaves no background after the optimised full-tag cut; with L1 the category split may have "
    f"less to separate."))
S.append(RLImage(fig(), width=170*mm, height=170*mm * 2.6 / 7.2))
S.append(P("Figure 1. Published v4.0c pilot templates (seeds 450–457, λ ≥ 9, arm M, x = 0), stacked by category: (a) "
           "signal, (b) conversion background before the floor. Yields are divided by the bin width.", sCap))
S.append(P("<b>Question.</b> On new seeds, with the cut fixed on calibration seeds, is the joint near/far fit's expected "
           "limit lower than the single spectrum's, by about the pilot's amount, under shared background variations and "
           "at a non-zero overlay?", sBox))

S.append(P("3. Design", sH1))
S.append(P("3.1 Samples and selection", sH2))
rows = [["Geometry, response", "simplified LHCb VELO of v4.0 (13 bands), configuration A1 of v4.0b, F_MAT = 0.25; event "
                               "arm M (measured z); 17 MeV ALP; conversion-only background with the parent toy's 1% tail "
                               "trimming"],
        ["Fit-term variants", "L0 (baseline) and L1, installed at run time by fitterm_v41.py; the event context is always "
                              "built under L0 and the variant is then applied (as in v4.1; checked by G0b)"],
        ["Overlay", "x = 0 and x = 100"],
        ["Seeds", "evaluation i = 700–799 (100, new); calibration j = 800–849 (50, new); excluded 50–699 (v3.5–v4.1, "
                  "including the v4.0c pilot seeds 450–457 and 460)"],
        ["Full-tag cut", "for each (variant, x): on every calibration seed, the v3.5 scan scan1 minimises the series' "
                         "UL proxy max(3, 2√B)/S over the grid none, −4 … 80 (step 1), 82 … 100 (step 2), first minimum on "
                         "ties; t is the lower median (median_low) of the 50 values; 'none' counts as −∞. The same t and the "
                         "same events enter the single and the joint fit"],
        ["Released diagnostic", "the same categories with no full-tag cut (all base candidates), as in the pilot"]]
S.append(table(H(["Item", "Value"]), [[P(a, sTDL), P(b, sTDL)] for a, b in rows], [34*mm, 136*mm]))
S.append(P("3.2 Statistic (unchanged from the pilot)", sH2))
for t in [
    "• Mass bins 0, 10, 14, 17, 20, 24, 35, 60 MeV; per-seed weighted yields are averaged over the evaluation seeds into "
    "one template per hypothesis and category. The averaged template is not read as 100 separate measurements.",
    "• Each bin is Poisson with expectation b + μs. The floor 0.05 is applied to every near and far bin; the single "
    "model uses the sum of the same floored near and far templates, so both fits see the same total expected background. "
    "Totals before and after the floor are reported.",
    "• For trial μ the ordering uses Σ n ln(1 + μs/b); the lower-tail probability under signal plus background is divided "
    "by the background-only one at the background-only median; the 0.05 crossing is found by Brent's method (xtol 1e-5) "
    "with 16,000 Poisson draws per hypothesis and toy seed 7261, the same for the single and the joint fit.",
    f"• {Rc} = {ULj}/{ULs}. The function is copied from pilot.py and G0 checks that it reproduces the pilot.",
]:
    S.append(P(t, sBullet))
S.append(P("3.3 Paired bootstrap", sH2))
S.append(P(
    f"For (L0, x = 0) and (L0, x = 100): 200 replicates; in each, 100 seed indices are drawn with replacement "
    f"(numpy default_rng, seed 41201, the same index sets for both conditions), the single and the joint templates are "
    f"averaged over the <i>same</i> drawn seeds, both ULs are recomputed with toy seed 7261, and their ratio is stored. "
    f"The 95% interval is the 2.5 and 97.5 percentiles (numpy linear interpolation). The interval describes the spread "
    f"from the finite seed sample with the statistic held fixed; it is not a nuisance-parameter interval. 200 replicates "
    f"are set by run time (about 6 s per pair of fits); with 200 replicates the 97.5 percentile itself carries a Monte "
    f"Carlo error, so a bound within about one bootstrap sd/10 of 1 should be read with that in mind."))
S.append(P("3.4 Shared background variations", sH2))
S.append(P(
    "Six fixed scenarios are applied one at a time (not combined) to the raw averaged background template of (L0, x = 0), "
    "before the floor; the signal is unchanged. They are fixed alternative templates, not nuisance parameters profiled "
    "in the likelihood. With b<sub>c,k</sub> the background in category c and mass bin k, centre m<sub>k</sub>, and "
    "u<sub>k</sub> = (m<sub>k</sub> − 30 MeV)/30 MeV ∈ [−1, 1]:"))
rows = [["norm ±", "b<sub>c,k</sub> × (1 ± 0.2) in both categories"],
        ["slope ±", "b<sub>c,k</sub> × (1 ± 0.2 u<sub>k</sub>), rescaled so that each category's total is unchanged "
                    "(factor ≥ 0.8 > 0)"],
        ["near → far", "near' = 0.8 near; far' = far + 0.2 near, bin by bin (total conserved)"],
        ["far → near", "far' = 0.8 far; near' = near + 0.2 far, bin by bin (total conserved)"]]
S.append(table(H(["Scenario", "Definition"]), [[P(a, sTDB), P(b, sTDL)] for a, b in rows], [30*mm, 140*mm]))
S.append(P("No scenario can make a bin negative; the logic tests check positivity and conservation. Floors 0.02 and "
           "0.10 are run for (L0, x = 0) and reported without prediction.", sBody))

S.append(P("3.5 Failure handling", sH2))
for t in [
    "• <b>Closure.</b> If G0 or G0b fails, the runner stops before any calibration or evaluation seed is generated "
    "(exit code 2); the verdict is NOT EVALUATED.",
    "• <b>Root search.</b> If Brent's method finds no 0.05 crossing in [10<super>−6</super>, 0.5], that UL is recorded "
    "as missing; no substitute value is used. A prediction that needs a missing value is NOT EVALUABLE. A bootstrap "
    "interval is computed from the successful replicates only if at most 10 of the 200 fail; otherwise C1 or S2 is "
    "NOT EVALUABLE. If any of C1–C4 is NOT EVALUABLE the verdict is INDETERMINATE.",
    "• <b>Environment.</b> Python, NumPy and SciPy versions are written to the closure and results files.",
]:
    S.append(P(t, sBullet))
S.append(P("4. Gates and Pre-Freeze Runs", sH1))
rows = [["G0", "Pilot reproduction", f"threshold from seed 460 and templates from 450–457 (published) reproduce "
                                     f"UL single {UL1!r}, joint {UL2!r}, released {ULR!r} with relative deviation ≤ 1e-9 "
                                     f"(full-precision values from pilot_results.json)"],
        ["G0b", "v4.1 path", "in-sample full-tag optimum (UL, t, S, B) for L0 and L1 at x = 0 and 100 on published v4.1 "
                             "seeds 500–509 equals v41_prereg_per_seed.csv (160 values, relative deviation ≤ 1e-9)"],
        ["G1", "Structure", "registered seeds disjoint from each other and from 50–699; every threshold defined; worker "
                            "state and L0 identity checked; selected yields ≤ all base yields; templates finite; 100 "
                            "seeds × 4 cells complete"]]
S.append(table(H(["Gate", "Name", "Criterion"]), [[P(a, sTDB), P(b, sTDL), P(c, sTDL)] for a, b, c in rows],
               [14*mm, 28*mm, 128*mm]))
S.append(P("If any gate fails, every prediction is NOT EVALUATED and all values are still reported.", sBody))
for t in [
    f"• <b>G0:</b> {'PASS' if g0['passed'] else 'FAIL'}; threshold {g0['threshold']:g}; maximum relative deviation "
    f"{g0['max_rel_deviation']:g}. <b>G0b:</b> {'PASS' if g0b['passed'] else 'FAIL'}; {g0b['n_values']} values, "
    f"{g0b['n_mismatches']} mismatches.",
    f"• <b>Smoke test</b> on unregistered seeds 0–3 (calibration 4–5) with 2 bootstrap draws: "
    f"{'PASS' if 'PASS' in SMOKE else 'FAIL'}. It printed only pass/fail and the calibrated thresholds of the unregistered "
    f"seeds 4–5; no category ratio was printed or inspected.",
    f"• <b>Logic tests:</b> {LT.group(1)} passed, {LT.group(2)} failed (seeds, scenario positivity and conservation, "
    "floor rule, decision boundaries, verdict).",
    "• <b>Lesson from v4.1:</b> the registered run writes its own G0 record (v41b_registered_closure.json) and never "
    "overwrites the pre-freeze file.",
    f"• <b>Environment at freeze:</b> Python {CLO['environment']['python']}, NumPy {CLO['environment']['numpy']}, "
    f"SciPy {CLO['environment']['scipy']} ({CLO['environment']['platform']}).",
    "• <b>Data at freeze:</b> seeds 700–849 have not been run.",
]:
    S.append(P(t, sBullet))

S.append(P("5. Predictions", sH1))
pr = [["C1", "Core (primary)", f"{Rc}(L0, x = 0) &lt; 1 and its paired-bootstrap 95% upper bound &lt; 1"],
      ["C2", "Core", f"|{Rc}(L0, x = 0) − R<sub>pilot</sub>| &lt; 0.05"],
      ["C3", "Core", f"{Rc}(L0, x = 0) &lt; 1 in each of the six shared background scenarios"],
      ["C4", "Core", f"{Rc}(L0, x = 100) &lt; 1"],
      ["S1", "Secondary", f"{Rc}(L1, x = 0) &gt; {Rc}(L0, x = 0)"],
      ["S2", "Secondary", f"paired-bootstrap 95% upper bound of {Rc}(L0, x = 100) &lt; 1"],
      ["D1", "Diagnostic", f"{ULj}(released)/{ULj}(cut) &gt; 1 (L0, x = 0)"]]
S.append(table(H(["ID", "Tier", "Criterion"]), [[P(a, sTDB), P(b, sTDL), P(c, sTDL)] for a, b, c in pr],
               [12*mm, 28*mm, 130*mm]))
S.append(P("5.1 Expectations", sH2))
for t in [
    f"<b>C1, C2.</b> The pilot gave {RP:.4f}. Its gain came from the different signal-to-background mix of the two "
    f"categories, which is expected to persist across independent seeds; 100 seeds average the templates more finely than eight. The "
    f"margin 0.05 is about two thirds of the pilot's gain.",
    "<b>C3.</b> Normalisation and slope act on both categories alike and should leave the ratio close to nominal; the "
    "migrations make the categories more or less alike and are the hardest test.",
    "<b>C4.</b> The overlay inflates σ<sub>z</sub>; the near window widens and the two categories become more alike, so "
    "the gain is expected to shrink but stay.",
    "<b>S1.</b> With L1 the background after the cut is nearly zero (v4.1), so the floor dominates both categories and "
    "the split has less to separate.",
    f"<b>D1.</b> In the pilot the released cut doubled the indicator ({ULR / UL2:.2f}).",
]:
    S.append(P(t, sBody))
S.append(P("5.2 Decision rules", sH2))
for t in [
    "• <b>Margins.</b> Every compared quantity is rounded to 10 decimals; a value equal to a margin is REFUTED; all "
    "criteria are strict.",
    "• <b>Verdict.</b> NOT EVALUATED if a gate fails; INDETERMINATE if any of C1–C4 is NOT EVALUABLE. C1 is the primary prediction: if C1 is refuted the verdict is NOT "
    "SUPPORTED whatever C2–C4 show. SUPPORTED if C1–C4 are all confirmed; PARTIAL if C1 is confirmed and any of C2–C4 "
    "is refuted.",
    "• <b>Reporting.</b> All four (variant, x) cells, the six scenarios, both floors, the released diagnostic, the "
    "bootstrap draws, the thresholds and the background totals before and after the floor are reported.",
]:
    S.append(P(t, sBullet))

S.append(P("6. Interpretive Limits", sH1))
for t in [
    "• The geometry is the one-dimensional line-of-flight caricature of v4.0 at η = 2; the only background is material "
    "conversions; the resolutions (σ<sub>z</sub> ~1 mm) and field are those of the earlier toy.",
    "• The UL is the pilot's toy indicator with fixed templates and an ad hoc floor; it is not an analysis limit, and the "
    "ratio, not the absolute value, is the quantity of interest.",
    "• The variations are fixed scenarios of one size (20%); they bound sensitivity to simple shape and migration "
    "changes but are not a systematic-uncertainty model.",
    "• The bootstrap reflects the finite seed sample only; template statistics within a seed and the toy draws are held "
    "fixed.",
]:
    S.append(P(t, sBullet))

S.append(P("7. Archived Code and Outputs", sH1))
S.append(P(
    f"run_v41b_prereg.py (md5 {RMD5}; --closure, --smoke, full run), logic_tests_v41b.py and its output, "
    "v41b_prefreeze_closure.json, closure_run.log, smoke_run.log, generate_v41b_prereg.py, v40c_pilot_results.json "
    "(published pilot output, unchanged); unchanged and MD5-verified: run_v41_prereg.py, fitterm_v41.py, "
    "v41_prereg_per_seed.csv, run_v40b_prereg.py … run_v32_prereg.py, fitterm_v33.py, pileup_v32.py, velo_geom_v40.py, "
    "v3x/v40/v40b reference data and frozen/. The registered run writes v41b_registered_closure.json, "
    "v41b_prereg_results.json, v41b_prereg_templates.csv and v41b_prereg_prediction_scorecard.csv."))

S.append(P("8. Future Directions", sH1))
S.append(P("Plan only: criteria, margins and validation of later studies are fixed in their own pre-registrations. "
           "Order: v4.1b → v4.2 → resolution-aware longitudinal term → later candidates.", sBox))
for t in [
    "• <b>v4.2 — VELO-like response.</b> A σ<sub>z</sub> scan from the toy's ~1 mm towards VELO-like values (taken from "
    "published VELO performance before freezing), then the nearly field-free region, one change at a time, with L0 and "
    "L1 on the same events. Proposed predictions: R<sub>UL</sub>(L0, arm M) rises towards the arm-T value as σ<sub>z</sub> "
    "falls, and the L0–L1 difference shrinks. The category ratio of v4.1b is reported at each σ<sub>z</sub> without "
    "prediction, so that the fit-term question and the category question are read under the same resolution.",
    "• <b>Resolution-aware longitudinal term.</b> Δχ²<sub>L</sub> with the band profile convolved with σ<sub>z</sub>, "
    "compared with L0 and L1, after v4.2 has fixed the resolution model; the category boundary can be treated the same "
    "way.",
    "• <b>Later candidates (not scheduled).</b> (i) An additional background class, π<super>0</super> Dalitz pairs "
    "(π<super>0</super> → γe<super>+</super>e<super>−</super>), which the toy does not model and which may enter a "
    "displaced selection through finite vertex resolution or displaced parent-particle decays; (ii) a two-dimensional "
    "geometry using the transverse flight distance beyond the present fixed-η line of flight, where L<sub>xy</sub> = "
    "|Δz|/sinh η carries no independent information. Each would be a separate pre-registered study after the resolution "
    "steps.",
    "• <b>Outside the scope of this series.</b> Full tracking covariance and detector-level reconstruction "
    "(Geant4-based simulation with the experiment's own software) are not attempted.",
]:
    S.append(P(t, sBullet))

S.append(P("9. DOI Chain", sH1))
chain = [("<b>v4.1b prereg</b>", DOI, "Near/far material categories in a joint mass fit — follow-up of v4.0c (this document)"),
         ("v4.1 post-reg", V41_POST, "Fit-term variants L0, L1, L2 — results (PARTIAL)"),
         ("v4.1 prereg", V41_PRE, "Position-only, full and two-stage tags with three fit-term variants"),
         ("v4.0c pilot", V40C, "Material categories in a joint dielectron mass fit — exploratory pilot (not pre-registered)"),
         ("v4.0b post-reg", V40B_POST, "FCC-ee-motivated material-budget scan — results (PARTIAL)"),
         ("v4.0 post-reg", V40_POST, "Two-stage discriminator in a simplified Run 3 LHCb VELO geometry — results (SUPPORTED)")]
S.append(table(H(["Version", "DOI", "Description"]), [[P(a, sTDB if a.startswith('<b>') else sTD), P(b, sTD), P(c, sTDL)]
                                                       for a, b, c in chain], [28*mm, 50*mm, 92*mm]))

REFS = ["[E1] J. Alimena et al., arXiv:2610.38932 [hep-ph] (2026).",
        "[L2] LHCb Collaboration, Evidence for the decay B<super>0</super> → μ<super>+</super>μ<super>−</super> and improved "
        "measurements of the decay B<sub>s</sub><super>0</super> → μ<super>+</super>μ<super>−</super>, arXiv:2611.00230 (2026).",
        "[S1] E. Smith, What monsters are lurking inside quantum loops?, Beyond Standard (beyondstandard.org), 1 December 2026.",
        "[V1] LHCb Collaboration, The LHCb Upgrade I, JINST 19 (2024) P05065, arXiv:2305.10515.",
        "[V3] M. Alexander et al., Mapping the material in the LHCb vertex locator using secondary hadronic interactions, "
        "JINST 13 (2018) P06008, arXiv:1803.07466.",
        "[N1] B. A. Nosek, C. R. Ebersole, A. C. DeHaven, D. T. Mellor, The preregistration revolution, Proc. Natl. "
        "Acad. Sci. USA 115 (2018) 2600.",
        f"[I1] {AUTHOR}, v4.0c exploratory pilot, DOI: {V40C}. [I2] {AUTHOR}, v4.1 pre-registration, DOI: {V41_PRE}. "
        f"[I3] {AUTHOR}, v4.1 post-registration, DOI: {V41_POST}."]
S.append(KeepTogether([P("10. References", sH1), P(REFS[0])]))
for r in REFS[1:-1]:
    S.append(P(r))
S.append(KeepTogether([P(REFS[-1]), Spacer(1, 3*mm), HRFlowable(width="100%", thickness=0.5, color=GREY),
                       P(f"Frozen simulation modules unchanged since v3.0 (MD5-verified). Pre-registration DOI {DOI}.", sFoot)]))
doc.build(S)
print(OUT)
