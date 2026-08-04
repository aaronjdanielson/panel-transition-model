"""Test the free baseline-to-transition cannabis offset before freezing the trend.

M0 (shared): baseline and transition cannabis share one level beta_A, plus a
linear month trend. M1 (offset): the baseline level beta_A0 is still shared, but
the transition level is beta_A0 + delta_A -- one extra parameter. The question is
whether the significant month trend survives once delta_A absorbs any
baseline-to-transition level difference.
"""

from scipy.stats import chi2

from data_analysis.baseline_joint import build_baseline, fit_offset, fit_shared
from data_analysis.registry import load_panel
from panel_transition import ConstantStayInflation, TransitionModel
from panel_transition.state_effects import linear

PANEL = "data/private/medication_panel_level_long.csv"
K = 10
BASE = (
    "raw_count ~ cannabis_at_baseline"
    " + C(registry_cohort, Treatment(reference='V2'))"
    " + age_z + age_missing + baseline_count_z + C(wave_to)"
)
TREND = BASE + " + cannabis_at_baseline:wave_to"


def prepared(panel, formula):
    return TransitionModel(
        formula, linear(K), stay_inflation=ConstantStayInflation()
    ).prepare(panel.subset(panel.informative))


def lr(name, richer, reduced, df):
    stat = 2.0 * (richer - reduced)
    print(f"{name:42s} chi2({df}) = {stat:6.2f}  p = {chi2.sf(stat, df):.4f}", flush=True)


def main():
    panel, _ = load_panel(PANEL, max_state=K)
    baseline = build_baseline(PANEL, max_state=K)

    shared_base = fit_shared(prepared(panel, BASE), baseline).loglike
    shared_trend = fit_shared(prepared(panel, TREND), baseline).loglike       # M0
    offset_base = fit_offset(prepared(panel, BASE), baseline)                 # M1 no trend
    offset_trend = fit_offset(prepared(panel, TREND), baseline)              # M1

    print(f"delta_A (offset, with trend) = {offset_trend['delta_A']:.3f} "
          f"(se {offset_trend['delta_A_se']:.3f})", flush=True)
    lr("trend in shared model (M0 vs shared, orig test)", shared_trend, shared_base, 1)
    lr("offset needed, with trend (M1 vs M0)", offset_trend["loglike"], shared_trend, 1)
    lr("offset needed, no trend (M1nt vs shared)", offset_base["loglike"], shared_base, 1)
    lr("*** trend survives the free offset (M1 vs M1nt)", offset_trend["loglike"], offset_base["loglike"], 1)


if __name__ == "__main__":
    main()
