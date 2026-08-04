"""Shared-beta_A baseline experiment: does modelling S0 sharpen the cannabis effect?

Compares the cannabis coefficient from the transition model alone (informative
participants only) with the shared coefficient from the joint baseline+transition
model (all participants), and tests the shared-scale assumption by a
shared-versus-free likelihood-ratio test.
"""

from scipy.stats import chi2

from data_analysis.baseline_joint import build_baseline, fit_baseline_alone, fit_shared
from data_analysis.registry import load_panel
from panel_transition import ConstantStayInflation, TransitionModel
from panel_transition.state_effects import linear

PANEL = "data/private/medication_panel_level_long.csv"
FORMULA = (
    "raw_count ~ cannabis_at_baseline"
    " + C(registry_cohort, Treatment(reference='V2'))"
    " + age_z + age_missing + baseline_count_z + C(wave_to)"
)
MAX_STATE = 10
SHARED = "cannabis_at_baseline"


def say(text):
    print(text, flush=True)


def main():
    panel, _ = load_panel(PANEL, max_state=MAX_STATE)
    informative = panel.subset(panel.informative)
    baseline = build_baseline(PANEL, max_state=MAX_STATE)
    say(f"participants: transition={informative.n_subjects}, baseline={baseline.states.size}")

    say("fitting transition model alone (informative only)...")
    transition = TransitionModel(
        FORMULA, linear(MAX_STATE), stay_inflation=ConstantStayInflation()
    ).fit(informative, method="fiml")
    alone = transition.coef_table().loc[[SHARED], ["estimate", "std_error"]]
    say("transition-only cannabis effect:\n" + alone.round(4).to_string())

    say("fitting joint model (shared beta_A, all participants)...")
    joint = fit_shared(transition.prepared, baseline, SHARED)
    say("\nJOINT MODEL COEFFICIENTS (transition block, then baseline block):")
    say(joint.coef_table().round(4).to_string())
    say("\nshared cannabis effect:\n" + joint.shared_row().round(4).to_string())
    se_gain = float(alone["std_error"].iloc[0] / joint.bse[SHARED])
    say(f"SE ratio (transition-only / shared) = {se_gain:.2f}x  (>1 means sharper)")

    say("shared-vs-free scale check...")
    free = transition.loglike + fit_baseline_alone(baseline)
    statistic = 2.0 * (free - joint.loglike)
    say(f"LR shared-vs-free chi2(1) = {statistic:.2f}  p = {chi2.sf(statistic, 1):.3f}")


if __name__ == "__main__":
    main()
