"""The refined scientific model: selected model plus a cohort-by-month interaction.

The cohort effect is the largest transition coefficient and cohort is partly a
data-generation feature (survey version, ascertainment), so its effect may drift
over follow-up. Adding one interaction term C(cohort):month earns its keep on
held-out score, AIC, and BIC (see experiments/small_ladder.py). This script fits
the selected and refined joint models and reports the refined full coefficient
table, the cohort effect by month, the cohort-by-month likelihood-ratio test, and
the (attenuated) cannabis joint Wald test.
"""

from scipy.stats import chi2

from data_analysis.baseline_joint import build_baseline, fit_shared
from data_analysis.registry import load_panel
from panel_transition import ConstantStayInflation, TransitionModel
from panel_transition.state_effects import linear

PANEL = "data/private/medication_panel_level_long.csv"
K = 10
WAVES = (3, 6, 9, 12)
COHORT = "C(registry_cohort, Treatment(reference='V2'))"
COHORT_MONTH = 'I(1 * (registry_cohort == "V1")):wave_to'    # one-df V1-vs-V2 differential slope
TREND = (
    f"raw_count ~ cannabis_at_baseline + {COHORT}"
    " + age_z + age_missing + baseline_count_z + C(wave_to)"
    " + cannabis_at_baseline:wave_to"
)
REFINED = TREND + f" + {COHORT_MONTH}"
CANNABIS = ["cannabis_at_baseline", "cannabis_at_baseline:wave_to"]


def joint(panel, baseline, formula):
    prepared = TransitionModel(
        formula, linear(K), stay_inflation=ConstantStayInflation()
    ).prepare(panel.subset(panel.informative))
    return fit_shared(prepared, baseline)


def say(text):
    print(text, flush=True)


def main():
    panel, _ = load_panel(PANEL, max_state=K)
    baseline = build_baseline(PANEL, max_state=K)
    selected, refined = joint(panel, baseline, TREND), joint(panel, baseline, REFINED)

    say("=== REFINED joint model coefficient table (non-threshold) ===")
    table = refined.coef_table()[["estimate", "std_error", "z_value", "p_value"]].round(4)
    say(table[~table.index.str.contains("threshold")].to_string())
    say("\n=== glance ===")
    say(refined.glance().to_string())

    beta_c = refined.params[f"{COHORT}[T.V1]"]                 # V1 vs V2 intercept (month 0)
    slope_c = refined.params[COHORT_MONTH]                     # V1 vs V2 differential slope / month
    say(f"\ncohort(V1 vs V2) effect by month (main {beta_c:+.3f} + slope {slope_c:+.4f} * month):")
    for m in WAVES:
        say(f"  month {m:2d}: {beta_c + m * slope_c:+.3f}")
    say(f"cohort x month slope coefficient = {slope_c:+.4f} (se {refined.bse[COHORT_MONTH]:.4f})")

    lr = 2.0 * (refined.loglike - selected.loglike)
    say(f"\ncohort x month, joint LR chi2(1) = {lr:.2f}  p = {chi2.sf(lr, 1):.4f}")
    for name, fit in [("selected", selected), ("refined", refined)]:
        w = fit.wald_test(CANNABIS)
        say(f"cannabis joint Wald ({name}): chi2(2) = {w['statistic']:.2f}  p = {w['p_value']:.4f}")


if __name__ == "__main__":
    main()
