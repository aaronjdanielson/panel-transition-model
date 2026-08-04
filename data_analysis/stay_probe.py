"""Compare the plain ordinal kernel with one-parameter stay-inflation.

Fits both models by FIML on the informative participants and reports the log
likelihood, a likelihood-ratio test on the single stay parameter, the fitted
staying probability rho, and the transition-weighted staying calibration gap.
"""

import numpy as np
from scipy.special import expit
from scipy.stats import chi2

from data_analysis.registry import load_panel
from panel_transition import ConstantStayInflation, TransitionModel
from panel_transition.diagnostics import compare_observed_predicted
from panel_transition.state_effects import linear

PANEL = "data/private/medication_panel_level_long.csv"
FORMULA = (
    "raw_count ~ cannabis_at_baseline"
    " + C(registry_cohort, Treatment(reference='V2'))"
    " + age_z + age_missing + baseline_count_z + C(wave_to)"
)


def staying_gap(fit):
    """Transition-weighted observed minus predicted probability of staying."""

    table = compare_observed_predicted(fit)
    stay = table[table.previous_state == table.next_state]
    weight = stay.transitions / stay.transitions.sum()
    return float((weight * (stay.observed - stay.predicted)).sum())


def main():
    panel, _ = load_panel(PANEL)
    informative = panel.subset(panel.informative)

    plain = TransitionModel(FORMULA, linear(15)).fit(informative, method="fiml")
    sticky = TransitionModel(
        FORMULA, linear(15), stay_inflation=ConstantStayInflation()
    ).fit(informative, method="fiml")

    rho = float(expit(sticky.raw_params[sticky.prepared.group_slices["stay_inflation"]][0]))
    statistic = 2.0 * (sticky.loglike - plain.loglike)
    print(f"plain   loglike = {plain.loglike:.2f}   staying gap = {staying_gap(plain):+.3f}")
    print(f"sticky  loglike = {sticky.loglike:.2f}   staying gap = {staying_gap(sticky):+.3f}")
    print(f"fitted rho = {rho:.3f}")
    print(f"LR chi2(1) = {statistic:.2f}   p = {chi2.sf(statistic, 1):.2e}")


if __name__ == "__main__":
    main()
