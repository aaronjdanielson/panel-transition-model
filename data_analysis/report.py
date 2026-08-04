"""Frozen primary model: R-style tables, stay inference, and the tail check.

Primary specification (see PLAN.md): state space K=10 (final category 10+),
constant structural stay inflation, direct FIML, profile-LR inference for the
stay probability. The full-support K=15 fit is reported as a support sensitivity.

    gamma0 = stay log-odds coefficient (reported/estimated on the logit scale)
    rho    = expit(gamma0) = structural-stay probability
"""

from scipy.special import expit

from data_analysis.registry import load_panel
from panel_transition import ConstantStayInflation, TransitionModel
from panel_transition.diagnostics import residual_persistence
from panel_transition.state_effects import linear

PANEL = "data/private/medication_panel_level_long.csv"
FORMULA = (
    "raw_count ~ cannabis_at_baseline"
    " + C(registry_cohort, Treatment(reference='V2'))"
    " + age_z + age_missing + baseline_count_z + C(wave_to)"
)
STAY = "stay_inflation[logit_rho]"
PRIMARY, SENSITIVITY = 10, 15


def rule(title):
    print("\n" + title)
    print("=" * 72)


def fit_pair(max_state):
    panel, _ = load_panel(PANEL, max_state=max_state)
    informative = panel.subset(panel.informative)
    plain = TransitionModel(FORMULA, linear(max_state)).fit(informative, method="fiml")
    sticky = TransitionModel(
        FORMULA, linear(max_state), stay_inflation=ConstantStayInflation()
    ).fit(informative, method="fiml")
    return plain, sticky


def main():
    plain, sticky = fit_pair(PRIMARY)

    rule(f"Primary model (K={PRIMARY}): plain ordinal kernel")
    print(plain.summary())
    rule(f"Primary model (K={PRIMARY}): stay-inflated kernel")
    print(sticky.summary())

    rule("Adding stay inflation improves fit (rho=0 is a boundary test)")
    print(sticky.lr_test(plain, boundary=True).round(4).to_string())

    rule("Structural-stay probability rho = expit(gamma0), profile-LR interval")
    gamma0 = float(sticky.params[STAY])
    profile = sticky.profile_interval(STAY)
    rho = expit(profile[["profile_low", "estimate", "profile_high"]].to_numpy())
    print(f"gamma0 (stay log-odds) = {gamma0:.4f}")
    print(f"rho (structural-stay probability) = {rho[1]:.3f}")
    print(f"profile-LR 95% CI on rho = [{rho[0]:.3f}, {rho[2]:.3f}]")

    rule("Mover--stayer tail check (residual persistence after stay-inflation)")
    print(residual_persistence(sticky).round(4).to_string())

    rule(f"Support sensitivity (K={SENSITIVITY}): coefficients are stable")
    _, sticky15 = fit_pair(SENSITIVITY)
    key = ["cannabis_at_baseline", "baseline_count_z",
           "C(registry_cohort, Treatment(reference='V2'))[T.V1]", STAY]
    both = sticky.params.loc[key].rename(f"K{PRIMARY}").to_frame()
    both[f"K{SENSITIVITY}"] = sticky15.params.loc[key]
    print(both.round(3).to_string())


if __name__ == "__main__":
    main()
