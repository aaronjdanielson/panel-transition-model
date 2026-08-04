"""Does state-dependent rho absorb the residual within-person persistence?

Fits constant rho and linear-in-state rho on the informative participants and,
for each, reports the log likelihood, the likelihood-ratio gain, the staying
calibration gap, and the mover--stayer dispersion test. If a state-dependent rho
drives the dispersion to one, the residual persistence was rigidity in a single
rho rather than latent heterogeneity.
"""

import numpy as np
from scipy.stats import chi2

from data_analysis.registry import load_panel
from panel_transition import (
    ConstantStayInflation,
    StateStayInflation,
    TransitionModel,
)
from panel_transition.diagnostics import compare_observed_predicted, residual_persistence
from panel_transition.state_effects import linear

PANEL = "data/private/medication_panel_level_long.csv"
FORMULA = (
    "raw_count ~ cannabis_at_baseline"
    " + C(registry_cohort, Treatment(reference='V2'))"
    " + age_z + age_missing + baseline_count_z + C(wave_to)"
)


def staying_gap(fit):
    table = compare_observed_predicted(fit)
    stay = table[table.previous_state == table.next_state]
    weight = stay.transitions / stay.transitions.sum()
    return float((weight * (stay.observed - stay.predicted)).sum())


def line(name, fit, reference=None):
    tail = residual_persistence(fit)
    parts = [
        f"{name:16s} k={len(fit.raw_params):2d}",
        f"ll={fit.loglike:9.2f}",
        f"gap={staying_gap(fit):+.3f}",
        f"dispersion={tail['dispersion']:.3f}",
        f"tail_p={tail['p_value']:.3f}",
    ]
    if reference is not None:
        degrees = len(fit.raw_params) - len(reference.raw_params)
        statistic = 2.0 * (fit.loglike - reference.loglike)
        parts.append(f"LRvsconst chi2({degrees})={statistic:.1f} p={chi2.sf(statistic, degrees):.1e}")
    print("  ".join(parts))


def main():
    panel, _ = load_panel(PANEL)
    informative = panel.subset(panel.informative)

    constant = TransitionModel(
        FORMULA, linear(15), stay_inflation=ConstantStayInflation()
    ).fit(informative, method="fiml")
    varying = TransitionModel(
        FORMULA, linear(15), stay_inflation=StateStayInflation(linear(15))
    ).fit(informative, method="fiml")

    line("constant rho", constant)
    line("linear-state rho", varying, reference=constant)


if __name__ == "__main__":
    main()
