"""Time-varying cannabis effect: constant vs linear-in-month vs wave-specific.

All three are joint baseline+transition models sharing the baseline cannabis
coefficient (Paper-1 structure). The transition cannabis term is elaborated:

    M0  constant          cannabis
    M1  linear in month   cannabis + cannabis:month
    M2  wave-specific      cannabis + cannabis:C(wave_to)

M0 nests in M1 nests in M2, so the baseline log likelihood is identical across
them and the joint log likelihoods are directly comparable by likelihood-ratio
tests. For M1 the shared main effect is the cannabis effect at month 0 -- the
baseline -- so the shared parameter has a clean interpretation.
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2

from data_analysis.baseline_joint import build_baseline, fit_shared
from data_analysis.registry import load_panel
from panel_transition import ConstantStayInflation, TransitionModel
from panel_transition.state_effects import linear

PANEL = "data/private/medication_panel_level_long.csv"
MAX_STATE = 10
WAVES = (3, 6, 9, 12)
BASE = (
    "raw_count ~ cannabis_at_baseline"
    " + C(registry_cohort, Treatment(reference='V2'))"
    " + age_z + age_missing + baseline_count_z + C(wave_to)"
)
MODELS = {
    "M0 constant": BASE,
    "M1 linear-month": BASE + " + cannabis_at_baseline:wave_to",
    "M2 wave-specific": BASE + " + cannabis_at_baseline:C(wave_to)",
}


def say(text):
    print(text, flush=True)


def cannabis_by_wave(params, model):
    """Return the cannabis log-odds effect at each wave for a fitted joint model."""

    main = params["cannabis_at_baseline"]
    effects = {}
    for wave in WAVES:
        if model == "M1 linear-month":
            effects[wave] = main + wave * params["cannabis_at_baseline:wave_to"]
        elif model == "M2 wave-specific":
            key = f"cannabis_at_baseline:C(wave_to)[T.{wave}]"
            effects[wave] = main + (params[key] if key in params.index else 0.0)
        else:
            effects[wave] = main
    return pd.Series(effects, name=model)


def main():
    panel, _ = load_panel(PANEL, max_state=MAX_STATE)
    informative = panel.subset(panel.informative)
    baseline = build_baseline(PANEL, max_state=MAX_STATE)

    fits, effects = {}, {}
    for name, formula in MODELS.items():
        say(f"fitting {name} (joint, shared baseline beta_A)...")
        prepared = TransitionModel(
            formula, linear(MAX_STATE), stay_inflation=ConstantStayInflation()
        ).prepare(informative)
        joint = fit_shared(prepared, baseline)
        fits[name] = joint
        effects[name] = cannabis_by_wave(joint.params, name)
        say(f"  loglike={joint.loglike:.3f}  params={len(joint.params)}")

    say("\n=== M0 (constant) joint coefficient table ===")
    say(fits["M0 constant"].coef_table().round(4).to_string())

    say("\n=== cannabis log-odds effect by wave ===")
    say(pd.DataFrame(effects).round(3).to_string())

    say("\n=== nested likelihood-ratio tests (transition block; baseline shared) ===")
    for richer, reduced, df in [
        ("M1 linear-month", "M0 constant", 1),
        ("M2 wave-specific", "M0 constant", 3),
        ("M2 wave-specific", "M1 linear-month", 2),
    ]:
        statistic = 2.0 * (fits[richer].loglike - fits[reduced].loglike)
        say(f"{richer:16s} vs {reduced:16s}  chi2({df})={statistic:6.2f}  p={chi2.sf(statistic, df):.3f}")


if __name__ == "__main__":
    main()
