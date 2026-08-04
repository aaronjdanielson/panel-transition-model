"""The selected scientific model and its R-style summaries.

Selected specification (scientific interpretability): a finite-state ordinal
transition kernel with structural stay-inflation, a linear previous-state basis
f(s) = theta*s, a linear-in-month cannabis trend (cannabis x month), and baseline
recruitment that shares the month-0 cannabis effect. Fit at K=10 on the
transition-informative participants (baseline sub-model over all participants).

The linear-month trend is only well identified once the baseline anchors the
month-0 cannabis effect: in the transition-only model the main effect and the
trend are collinear (weak individually), whereas the joint model identifies both.
This script reports both frameworks and the trend's likelihood-ratio test in each.
"""

from scipy.stats import chi2

from data_analysis.baseline_joint import build_baseline, fit_shared
from data_analysis.registry import load_panel
from panel_transition import ConstantStayInflation, TransitionModel
from panel_transition.state_effects import linear

PANEL = "data/private/medication_panel_level_long.csv"
K = 10
WAVES = (3, 6, 9, 12)
BASE = (
    "raw_count ~ cannabis_at_baseline"
    " + C(registry_cohort, Treatment(reference='V2'))"
    " + age_z + age_missing + baseline_count_z + C(wave_to)"
)
TREND = BASE + " + cannabis_at_baseline:wave_to"                 # linear-in-month cannabis trend


def transition_fit(panel, formula):
    """Fit the ordinal + stay, linear f(s) transition model on the informative set."""

    informative = panel.subset(panel.informative)
    return TransitionModel(
        formula, linear(K), stay_inflation=ConstantStayInflation()
    ).fit(informative, method="fiml")


def joint_fit(panel, baseline, formula):
    """Fit the same transition model jointly with the shared-baseline sub-model."""

    prepared = TransitionModel(
        formula, linear(K), stay_inflation=ConstantStayInflation()
    ).prepare(panel.subset(panel.informative))
    return fit_shared(prepared, baseline)


def say(text):
    print(text, flush=True)


def main():
    panel, _ = load_panel(PANEL, max_state=K)
    baseline = build_baseline(PANEL, max_state=K)

    const_t, trend_t = transition_fit(panel, BASE), transition_fit(panel, TREND)
    lr_t = 2.0 * (trend_t.loglike - const_t.loglike)
    say("=== SELECTED TRANSITION MODEL (ordinal + stay, linear f(s), linear-month cannabis) ===")
    say(str(trend_t.summary()))
    say("\n" + trend_t.glance().to_string())
    say(f"\nlinear-month trend, transition-only LR chi2(1) = {lr_t:.2f}  p = {chi2.sf(lr_t, 1):.3f}")

    const_j, trend_j = joint_fit(panel, baseline, BASE), joint_fit(panel, baseline, TREND)
    lr_j = 2.0 * (trend_j.loglike - const_j.loglike)
    main_effect = trend_j.params["cannabis_at_baseline"]
    slope = trend_j.params["cannabis_at_baseline:wave_to"]
    say("\n\n=== SELECTED JOINT SCIENTIFIC MODEL (baseline recruitment, shared beta_A) ===")
    say(trend_j.coef_table()[["estimate", "std_error", "z_value", "p_value"]].round(4).to_string())
    say("\n" + trend_j.glance().to_string())
    say("\ncannabis log-odds effect by month (main + slope*month):")
    for month in WAVES:
        say(f"  month {month:2d}: {main_effect + month * slope:+.3f}")
    say(f"\nlinear-month trend, joint LR chi2(1) = {lr_j:.2f}  p = {chi2.sf(lr_j, 1):.3f}")


if __name__ == "__main__":
    main()
