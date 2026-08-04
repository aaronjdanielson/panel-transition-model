# Plan — fitting `panel-transition-model` to the registry data

Status: planning only. No model code written. Follows `repo_rules.md`
(short, R-style files; validate against external sources; do not commit).

**Terminology.** This is likelihood **fitting**, not "training." Use *fit,
estimate, likelihood, inference, prediction, standardization* throughout. We
maximize a specified likelihood and report model-based inference.

**Parity targets are external until reproduced.** The upstream CSV, the prior
stay-term finding, and the frozen OR ≈ 0.67 / contrast ≈ +0.074 are **external
parity targets**, not verified facts, until the real-data loader reproduces their
sample, design, encoding, and likelihood exactly (see *Parity ladder*).

## Progress (Phases 0–5 done)

- **Transition-family abstraction** (`src/panel_transition/families/`): the
  likelihood now consumes only `P_ij` matrices, so outcome distributions are added
  by writing a family, not by editing `likelihood.py`. `base.py` (interface),
  `ordinal.py` (`Ordinal`, exposes `.layout` for back-compat), `count.py`
  (`Poisson`, top-coded `NegativeBinomial` NB2 via scipy pmf/sf; `alpha=exp(delta)`),
  `stay.py` (generic `StayInflated` wrapper — works for ordinal *and* count).
  `TransitionModel(formula, family=…)` is the new path; `TransitionModel(formula,
  state_effect, stay_inflation=…)` still builds `Ordinal`/`StayInflated` under the
  hood, so **all prior tests pass unchanged** (ordinal summary keeps its exact
  title). New tests: `test_count_family.py`. Real-data 4-model comparison
  (O0/O1/C0/C1): `experiments/compare_families.py`. **Result (K=10, 961):
  ordinal+stay wins (AIC 3944) >> NB2+stay (4092) >> ordinal (4210) >> NB2 (4464);
  stay-inflation essential in both families; NB2 alpha=0.07; FIML=EM to 2.7e-6.**
- **Held-out scoring + participant CV** (`src/panel_transition/scoring.py`,
  `TransitionResults.score`): `score()` evaluates the observed-data log likelihood
  on a held-out panel via `TransitionDesign.transform_new` (applies the *fitted*
  coding to new participants — no refit/rank-check, the fix for folds where a
  covariate is constant). `cross_validate(model, panel, folds, seed)` gives the
  held-out log score with identical folds per candidate. Used to pick f(s):
  `experiments/select_state_basis.py` (fair bases only — linear, log1p,
  natural_spline df=3, categorical; hand-knotted piecewise excluded). In-sample:
  family settled (ordinal+stay by ~150 AIC), f(s) within ~8 AIC (AIC→spline,
  BIC→linear) → CV is the tiebreaker.
- **Scientific interpretation:** raw transition beta_A is conditional-on-previous-
  state and not cross-family comparable. Report standardized counterfactual
  estimands instead (`estimands.directional_probabilities`, `sustained_probability`,
  `state_occupancy` with `set_values={cannabis:1/0}` + `raw_params` draws for CIs):
  P(decrease by m12), P(never above baseline), expected count contrast. Added to
  the qmd (scientific-conclusions section + predicted next-count figure by cannabis).
  Remaining count work: RPS/directional-Brier held-out metrics, statsmodels/`cold`
  external validation, INAR as a later phase.

- **Baseline sub-model with shared β_A** (`data_analysis/baseline_joint.py`):
  joint `L = P(S0|X; β_A) · L_transition(β_A)`, cannabis coefficient shared;
  baseline ordinal over **all 3212**, transition over the 961 informative;
  exclude baseline_count (it is S0); reference coding (drop Intercept, one cohort
  dummy). Recruiting everyone sharpens cannabis **SE 0.41 → 0.065 (6.3×)**, shared
  β_A = **−0.110**. But **shared-vs-free LR χ²(1)=4.60, p=0.032** — one common
  cannabis scale is mildly rejected; the pooled estimate leans on the baseline
  (cross-sectional) term. Report both, note the caveat.
- **Time-varying cannabis** (`data_analysis/wave_cannabis.py`): joint models with
  constant / linear-in-month / wave-specific cannabis. **Linear-month wins** —
  cannabis effect trends −0.22 (wk3) → −0.75 (wk12), **LR vs constant χ²(1)=6.71,
  p=0.010**; wave-specific adds nothing beyond linear (χ²(2)=2.61, p=0.27). For the
  linear model the shared main effect is the cannabis effect at month 0 = the
  baseline, the cleanest shared interpretation.
- **Transparency doc** `qmds/experiments.qmd` (renders to HTML): equations + code +
  coefficient tables + figures for every experiment. Render with
  `QUARTO_PYTHON=.venv/bin/python PYTHONPATH=../src:.. quarto render experiments.qmd`
  (needs the `panel-venv` kernel; deps ipykernel/nbformat/matplotlib/jupyter-cache
  in the venv).

- **Phase 0:** venv + editable install; fixed one read-only-array compat bug in
  `natural_spline`; suite green (72 passed, 1 R-skip).
- **Phase 1:** `data/private/` (gitignored) + `manifest.json`/`schema.json`/
  `synthetic_example.csv`; `registry.py` loader (UUID → `analysis_id`, frozen
  standardization) and `audit.py` — **all 9 integrity checks pass** on the real
  data (incl. baseline count == month-0 count, 3212/3212). Panel: 3212 subjects,
  16 states, 961 transition-informative, 2251 baseline-only.
- **Phase 3:** `response.py` `response_frame()` — forward-sweep, no future leakage
  (tested); 12,848 person-waves; response 0.165→0.090 by wave, 0.069 vs 0.231 by
  prev-observed.
- **Phase 4:** plain-ordinal FIML on the 961 informative participants (38 s;
  baseline-only give `L=1`, so estimates equal the full-panel MLE). **OR(higher
  count) = 0.725**, matching the pre-stay external target (0.72). Persistence
  **confirmed**: transition-weighted observed P(stay) = 0.556 vs predicted 0.378,
  **residual +0.178** — the plain kernel over-predicts change, reproducing the
  prior calibration gap. The full 3212-panel fit is too slow on numpy/scipy; the
  informative subset is the practical fit route (standardization in Phase 5 still
  uses the full baseline distribution).
- **Phase 5:** structural one-parameter stay-inflation in the kernel —
  `stay_inflation.py` (`ConstantStayInflation`, `p=(1-ρ)q+ρ·1[s'=s]`,
  `logit ρ=γ0`), wired through `model.py` so FIML and EM both use it; new
  `PanelData.subset()`. On the informative panel the single parameter **closes the
  gap**: staying calibration **+0.178 → −0.011**, loglike **−2126.6 → −1985.5**
  (LR χ²(1) = 282, p ≈ 3e-63), **fitted ρ = 0.349**. Suite 81 passed. Probe:
  `data_analysis/stay_probe.py`.
- **Persistence tail check (mover–stayer):** new `diagnostics.residual_persistence`
  — a person-level dispersion of observed-minus-expected stays among
  consecutive-observed intervals, with a parametric-bootstrap null. On the
  informative panel after stay-inflation: **dispersion = 1.335 vs null 1.00,
  p = 0.001** (247 persons, 684 intervals) — residual within-person persistence
  survives ρ. Ruled out rigidity: state-dependent ρ (`StateStayInflation`,
  `logit ρ = γ0 + γ1·f(s)`) adds nothing (**LR χ²(1) = 0.0, p = 0.92**; dispersion
  unchanged). So the persistence is **person-level, not state-level** — a genuine
  mover–stayer signal; the tail model is a 2-class mixture, not a richer ρ.
- **Inference fix:** the sparse top states (occupancy at 11–14 is {5,4,2,2}) leave
  those thresholds unidentified → near-singular Hessian → Wald SE for ρ is
  unreliable (Wald p = 0.24 contradicts LR p ≈ 0). Added
  `TransitionResults.profile_interval` (LR-inversion CI, valid under singular
  information) and generalized `load_panel(path, max_state)` for merge refits.
  A merged-top-states refit (`max_state=10`) **converges** (grad 8e-5), leaves the
  substantive coefficients unchanged (cannabis −0.402→−0.401, cohort
  −2.48→−2.48, baseline_count 1.38→1.31), and profiles cleanly:
  **ρ = 0.351, profile-LR 95% CI [0.310, 0.390]** — precise and decisively nonzero.
  Wald overstates the ρ interval ~4× (mixture-weight likelihood is non-quadratic);
  report **profile-LR / LR, not Wald**, for ρ. Probes: `state_rho_probe.py`,
  `report.py` (full-model profiling is impractically slow on the sparse-threshold
  problem — profile on the merged model).

## Frozen primary specification (Paper 1)

Decision (locked): freeze the constant-stay, K=10 model and move forward. The
two-class mixture is **not** a prerequisite for Paper 1 — the residual persistence
is documented as a limitation and monitored, not modeled now.

**Primary model**
- State space **K=10** (final category `10+`). States 11–14 hold ≤5 obs each and
  caused the near-singular Hessian / non-convergence; merging restores convergence
  and leaves the cannabis and cohort effects essentially unchanged.
- **Constant** structural stay inflation `p_ij = ρ·1[s'=s] + (1-ρ)q_ij`. State
  dependence is not justified (LR χ²(1)=0.0, p=0.92).
- Prespecified `f(s)`, the covariate encoding, **direct FIML** primary, **EM** as
  an optimum check, **profile-LR** inference for ρ.

**Sensitivity (record, do not treat as primary)**
- Full support **K=15** (numerically exact); coefficients are stable.
- **State-dependent ρ(s)** = `γ0 + f(s)'γ` (the null comparison above).

**Reporting rules**
- Two scales, named distinctly: **γ0** = stay log-odds coefficient;
  **ρ = expit(γ0)** = structural-stay probability. Never call both ρ.
  Report **ρ = 0.351, profile-LR 95% CI [0.310, 0.390]** (from the K=10 fit).
- ρ = 0 is a **boundary** null (plain kernel = boundary of the mixture weight), so
  the LR reference is `0.5·χ²(0) + 0.5·χ²(1)` (`lr_test(..., boundary=True)`), not
  χ²(1). Here LR ≈ 282 is overwhelming under either reference. Report
  boundary-adjusted p < 0.001.
- The **Wald** SE/interval for ρ is unreliable (mixture-weight likelihood is
  non-quadratic; Wald ~4× too wide). Report profile-LR / LR, not Wald.
- Do not claim the tail diagnostic proves a two-class population — it establishes
  residual within-person persistence beyond the first-order model, which several
  mechanisms (stable heterogeneity, a continuous random effect, ≥2 latent classes,
  2nd-order dependence, omitted history, family misspecification, reporting
  persistence) can produce.

**Prespecified trigger to revisit the mixture** — build it only if ALL hold:
(1) residual persistence remains under both ordinal+stay and NB2+stay; (2) it
replicates under participant-level resampling; (3) it materially worsens held-out
trajectory prediction; (4) the primary cannabis estimand shifts by more than a
prespecified clinical tolerance; (5) a two-class fit gives stable class prevalence
and parameters across initializations and bootstrap samples. A significant tail
test alone is not enough. If built, start with the narrowest form: `C_i ~
Bernoulli(π)`, `logit ρ_ic = γ0c`, sharing thresholds, `f(s)`, and all covariate
effects (two persistent stay propensities, not two full transition systems).

## Assessment

The library is a mature, externally-validated **engine**: FIML + EM at a common
optimum, observed-information inference, previous-state bases
(`linear` / `categorical` / `log1p` / `natural_spline` / `piecewise` — **no
monotone/I-spline**), a *fixed*-λ MNAR selection model, and the clinical estimands
(sustained / directional / occupancy / trajectory). 67 tests pass; checked against
`statsmodels`, brute-force enumeration, and the Cole/Rohde references.

The gap is the real-data application layer. Nothing reads real files
(`data_analysis/` empty, `experiments/` a stub, `examples.py` uses
`simulate_model`). The real long panel already exists
(`../research-cannabis/full_likelihood_model/data/medication_panel_level_long.csv`)
and maps closely onto `PanelData.from_long`.

Known missing pieces to build: a **structural stay mechanism**, a **fitted
response model**, an **IPW estimator**, a participant **bootstrap** wrapper, and a
corrected **sequential-MAR simulator**.

## Data & privacy

Reuse the already-built long panel (do not rebuild from SQL — that mixes
data-engineering with statistical-model validation). Do **not** copy identifiable
data into version control.

```text
data/
├── private/                 # gitignored
│   └── medication_panel_level_long.csv
├── manifest.json            # tracked
├── schema.json              # tracked
└── synthetic_example.csv    # tracked
```

`manifest.json` records `source`, `sha256`, `rows`, `subjects`, `created_by_commit`,
`schedule`. Replace `roc_uuid` with a local sequential `analysis_id`; the mapping
never appears in tables, logs, simulations, or shared artifacts.

## Top-code semantics (freeze before fitting)

The data layer defines `S_ij = min(Y_ij, K)` and labels the final state `K+`. So
`max_state=15` gives `{0,…,14,15+}`, not necessarily exact `0..15`. From the raw
state-support table, pick:
- no raw value > 15 → `max_state=15` is numerically exact (label still `15+`);
- values > 15 collapse into 15 → `max_state=15`;
- keep 15 exact, collapse only ≥16 → `max_state=16` (`0..15,16+`).

Loader must verify `Y_i0 == baseline_total_medication_count_i` or tabulate exactly
why they differ.

## Preprocessing (before `PanelData`)

`from_long` requires baseline covariates complete and time-varying predictors
present at each interval start (never carried forward silently). So preprocess
`age` first, with **explicit transformed columns** (not hidden in a formula):

```python
age_missing = age.isna().astype(int)
age_filled  = age.fillna(age.median())
age_z       = (age_filled - age_mean) / age_sd
```

Freeze and record median, mean, sd, reference cohort, category levels. Example
outcome formula:

```python
formula = ("raw_count ~ cannabis_at_baseline"
           " + C(registry_cohort, Treatment(reference='v2'))"
           " + age_z + age_missing + baseline_count_z + C(wave_to)")
```

`anxiolytic` is **not** in the canonical CSV columns — add it upstream or omit it
from the first response-model spec.

## Persistence: `f(s)` cannot solve it — add structural stay-inflation

`f(s)` shifts every cutpoint by an origin-state-specific amount; it re-centers the
next-state distribution but **cannot place extra mass specifically on `s' = s`**.
It cannot distinguish "state-5 starters tend to high next counts" from "state-5
starters have an exceptional probability of staying exactly at 5."

**Minimal extension.** With the existing ordinal kernel `q_ij(s,s')`, add a
structural stay probability `ρ_ij = expit(Z_ij' γ)` and

```
p_ij(s,s') = (1 - ρ_ij) q_ij(s,s') + ρ_ij · 1[s' = s]
```

so `p_ij(s,s) = ρ_ij + (1-ρ_ij) q_ij(s,s)` and off-diagonals scale by `(1-ρ_ij)`.
Rows still sum to one; support stays coherent; the forward/backward recursions are
unchanged; complexity stays `O(n J M²)`; only transition-matrix construction
changes; intercept-only adds one parameter. First spec: `logit(ρ_ij) = γ0`, then
consider wave/treatment dependence.

**Decide inclusion** by all three: (1) observed vs predicted no-change
probabilities; (2) held-out participant-level log likelihood; (3) LRT / information
criterion. A CV one-SE rule is fine for *predictive* selection but creates
post-selection issues for coefficient inference — since persistence is already
anticipated, **prespecify the one-parameter stay model** and treat the plain
ordinal kernel as the reduced comparator.

**Stay-inflation is local, not a mover–stayer.** ρ adds an interval-specific extra
probability of remaining; it is *not* persistent latent heterogeneity (Cook et al.
mover–stayer; Cheon et al. mixture-transition). So the diagnostic sequence has a
tail: after fitting stay-inflation, check whether **residual individual
persistence** remains (repeated within-subject staying beyond ρ); only then
consider a two-class mixture-transition. A stress test — generate from two latent
transition classes, fit plain vs stay-inflated vs 2-class, compare estimand bias —
shows whether a local persistence term masks between-person heterogeneity.

Correction: a **monotone previous-state basis is not available** in
`state_effects.py` (it has linear, `log1p`, categorical, piecewise-linear,
natural-spline).

## Inference — observed information is already participant-level

The likelihood factors by participant, `ℓ(θ) = Σ_i ℓ_i(θ)`, where each `ℓ_i` is
the joint likelihood of that participant's full observed trajectory. Repeated waves
are **not** treated as independent, and the inverse observed information **is** the
model-based covariance for this participant-level likelihood. A participant
bootstrap is a *robustness* method (nonlinear estimands, finite-sample, curvature,
misspecification), **not** required merely because the data are longitudinal.

Uncertainty hierarchy:
1. observed-information covariance for coefficients;
2. parametric simulation for standardized estimands;
3. participant bootstrap on the primary and key sensitivity models;
4. optional subject-level sandwich for misspecification.

**Reporting trap.** `sustained_probability()` returns
`std_error_between_subjects` — heterogeneity of participant fitted probabilities
÷ √n, **not** the parameter-estimation uncertainty of the standardized probability.
Use `parametric_interval()` for parameter uncertainty.

**Baseline-only participants contribute `L_i = 1`** only under the *conditional
outcome likelihood with ignorable MAR* (all follow-up weights one, rows sum to one,
forward scales one). Not true when the baseline distribution is modeled, an explicit
response likelihood is included, or the fixed-λ MNAR selection model is fitted
(then missing responses carry state-dependent probabilities and inform the response
coefficients).

## Response (nonresponse) modeling

The repo has **no fitted response model** (`IgnorableMAR` omits it;
`FixedLambdaSelection` is a fixed-λ device). Build a data-driven, wave-level model
of participation. Three conceptual guards:

**1. Predictive performance does not validate MAR.** Do **not** claim high
predictability supports MAR. High CV AUC / low log-loss means *observed history is
informative about who responds*; it does **not** imply
`R_ij ⟂ S_ij^mis | H_{i,j-1}^obs`. Weak performance does not imply MNAR either.
Defensible framing: the response model characterizes observed predictors of
participation, evaluates positivity and weight stability, and supplies the
observed-history component of robustness analyses — it **cannot verify MAR**.

**2. No future information in predictors.** The "monotone-vs-intermittent flag"
leaks the eventual response pattern into an earlier-wave prediction. At wave `j` use
only quantities defined through `j-1`, built sequentially before revealing `R_ij`:
`response_previous`, `responses_seen_prior`, `misses_prior`,
`response_fraction_prior`, `ever_missed_prior`, `ever_returned_after_prior_miss`,
`last_observed_count`, `waves_since_last_observation`, `last_observed_change`,
`has_last_observed_change`. Call it `last_observed_count` (observed-history feature),
not "LOCF."

**3. AUC residuals cannot calibrate λ.** The unexplained portion of response
prediction is not an identified amount of MNAR dependence and must not set the
selection parameter. The sensitivity model is
`logit P(R_ij=1 | S_ij=s, H^obs) = W_ij' ζ + λ h(s)`. Report the **full-range** odds
ratio `OR_{K:0} = exp{λ[h(K) − h(0)]}` (for linear, `K=15`: `exp(15λ)`), not the
current per-unit `exp(λ)`. Calibrate `λ` by clinical elicitation, comparison with
observed covariate effects in the response model, external studies, symmetric
ranges, and tipping-point analysis — the response model gives context, not
identification.

**Complexity ladder** (which features are salient):

| Model | Adds |
|---|---|
| R0 | wave only |
| R1 | + baseline features |
| R2 | + response history |
| R3 | + observed-data history |
| R4 | + interactions / splines |
| R5 | nonparametric (tree/boosting) — ceiling + importances only |

**Metrics** (participant-grouped folds; no participant crosses folds): out-of-fold
**log loss**, **Brier**, **calibration intercept & slope**; AUC as secondary
discrimination. Final parametric model = logistic GLM with **participant-clustered
covariance**; the ML comparator has **no inferential coefficient table**.

**Modular files** (keep `scikit-learn` out of the core likelihood package):

```text
src/panel_transition/
├── response.py          # ResponseFrame.from_panel + parametric logit ladder
├── response_results.py  # R-style tables + CV results
└── response_ml.py       # optional tree/boosting ceiling models
```

```python
response_data = ResponseFrame.from_panel(panel, baseline=(
    "cannabis_at_baseline", "registry_cohort", "age_z", "age_missing",
    "baseline_count_z"))
ladder = fit_response_ladder(response_data, formulas={
    "R0": "response ~ C(wave_to)",
    "R1": "response ~ C(wave_to) + cannabis_at_baseline + C(registry_cohort)"
          " + age_z + age_missing + baseline_count_z",
    "R2": "... + response_previous + response_fraction_prior + misses_prior",
    "R3": "... + last_observed_count + waves_since_last_observation"
          " + last_observed_change + has_last_observed_change",
}, folds=5, seed=...)
```

`scikit-learn` as an optional extra, not a core requirement:

```toml
[project.optional-dependencies]
response-ml = ["scikit-learn"]
```

## IPW is a separate phase, not `1/P(R)`

The longitudinal weight is not `1/P̂(R_ij=1)`. For monotone dropout it is a product
of stabilized conditional retention ratios through wave `j`,
`W_ij = Π_{ℓ≤j} P(R_iℓ=1 | num. history) / P(R_iℓ=1 | H_{i,ℓ-1}^obs)`. For
intermittent nonresponse the correct weight depends on the estimating equation and
which contribution is weighted (an adjacent-transition estimator may need the
probability that *both* endpoints are observed). Sequence: build `response.py` →
inspect positivity/calibration → define the exact IPW estimand and estimating
equation → then `ipw.py` with stabilization and truncation diagnostics.

## Fix the sequential-MAR simulator before any MAR experiment

`simulation.py`'s `previous_state_effect` computes response from the **true**
previous state `S_{i,j-1}` even when that state was unobserved — after an
intermittent miss this is not sequential MAR. Replace with a recursive
observed-history simulator based on the last observed state `S_{i,L_ij}`,
`R_{i,j-1}`, `Σ_{ℓ<j} R_iℓ`, and `j − L_ij`; maintain `last_observed_state` and
update it only when a response occurs. This precedes every MAR recovery experiment.

## Parity ladder (validate in layers)

Do not expect exact agreement until every detail matches. Check, in order:
1 input checksum · 2 subject/row counts · 3 state encoding & overflow · 4 response
masks · 5 feature matrix · 6 `f(s)` · 7 stay mechanism · 8 **likelihood at a frozen
θ\*** · 9 fitted coefficients · 10 standardization population & estimand.

The strongest check is `ℓ_new(θ\*) = ℓ_reference(θ\*)` at a frozen parameter vector,
then agreement at the optimum — not merely `ÔR ≈ 0.67`. If this package lacks the
reference stay term, coefficient disagreement is *expected*, not a failure.

## Related work, novelty, and added experiments

From `deep-research-report-related_work.md`.

**Positioning.** The contribution is the *integration, implementation, and
validation*, not any single component. Prior art covers each piece:
categorical-Markov-MNAR (Huang & Brown 1999, before Cole 2005), ordinal
transitions (Lee & Daniels 2007; Rohde 2024), FIML over missing categorical
states, EM, fixed-λ sensitivity (Kurland & Heagerty 2004), and mover–stayer /
mixture-transition (Cook; Cheon). Cole and Rohde are the right external validation
anchors (already tested). Do not claim any component as new.

**Marginal vs conditional (reporting caution).** The transition coefficient is
*conditional on the previous state*; do not report it as a population-average
effect. The population summary is the standardized estimand, which is not the same
parameter as a marginalized-transition coefficient (Heagerty; Lee & Daniels).
Report standardized trajectory estimands, optionally contrasted with a marginalized
transition fit.

**MNAR: vary the mechanism, not only λ (Tsonaka et al.).** A conclusion can be
stable across λ within the selection model yet flip under a shared-parameter
mechanism. The simulation program must include **≥2 MNAR truths** — state-dependent
selection and a shared-latent mechanism.

**Experiments to add** (validation program): (1) second-order Markov stress test
(fit first-order to a 2nd-order truth); (2) marginal-vs-conditional; (3) MNAR
mechanism-misspecification (selection vs shared-parameter); (4) monotone-vs-
intermittent at fixed observed-count; (5) local-persistence vs latent-heterogeneity;
(6) likelihood-vs-IPW (Kurland–Heagerty: stabilized weights, positivity, correct
and misspecified outcome models).

**Bibliography:** Huang & Brown 1999; Cole 2005; Molenberghs, Kenward & Lesaffre
1997; Heagerty 2002; Kurland & Heagerty 2004; Lee & Daniels 2007; Albert & Follmann
2003; Yang 2007; Rezaei Ghahroodi 2009; Tsonaka 2010; Cheon 2014; Rohde 2024;
Rubin 1976; Little 1993; Daniels & Hogan 2000.

## Remaining order (post-freeze)

Phases 0–5 plus the tail check and stay-inference fix are done (see Progress).
With the primary model frozen, the remaining order is:

1. **Freeze the primary ordinal model** — done above (K=10, constant ρ, FIML
   primary, EM optimum check, profile-LR for ρ; K=15 and ρ(s) as sensitivities).
2. **Count-transition competitors** — compare `ordinal`, `ordinal+stay`, `NB2`,
   `NB2+stay` on common outputs (held-out trajectory log-lik, ranked probability
   score, no-change calibration, decrease/same/increase calibration, month-12
   state distribution, sustained-reduction probability, cannabis contrast). Never
   compare ordinal and NB cannabis coefficients directly — different scales. Some
   residual tail may be transition-family, not a discrete class.
3. **Response-model ladder** — observed-history frame (done), participant-grouped
   CV, response calibration, positivity/weight diagnostics, cluster-robust logit.
4. **IPW comparator** — specify the estimating equation first; longitudinal IPW is
   not `1/P(R)` and depends on which transition endpoints are required.
5. **MNAR sensitivity** — fixed-λ selection with an interpretable full-range OR
   `OR_{10:0}=exp{λ[h(10)-h(0)]}`; check treatment conclusion jointly across
   ordinal-vs-NB family and MAR-vs-MNAR.

The detailed phase table below predates the freeze; treat it as background.

## Revised phase order

| Phase | Work |
|---|---|
| 0 | Install, rerun tests, fix stale import examples and simulator MAR terminology |
| 1 | Private data manifest, loader, integrity checks, descriptive dropout tables |
| 2 | Freeze preprocessing, state cutoff, cohort coding, covariate recipe |
| 3 | Build observed-history response frame; fix sequential-MAR simulation |
| 4 | Fit plain ordinal model; diagnose diagonal persistence |
| 5 | Add minimal stay inflation if required; compare by likelihood, calibration, grouped CV |
| 6 | Fit final FIML model; verify same optimum with EM |
| 7 | Coefficient inference, parametric estimand intervals, selected participant bootstraps |
| 8 | Response-model ladder, positivity diagnostics, then explicitly defined IPW comparator |
| 9 | Calibrated fixed-λ MNAR sensitivity (full-range OR) |
| 10 | Frozen application pipeline and parity checks against the previous implementation |
| 11 | Paper tables, figures, and application section |

## Immediate files to write

```text
data_analysis/    : registry.py, audit.py, config.toml
src/panel_transition/ : response.py, response_results.py
tests/            : test_registry.py, test_response_frame.py, test_response_models.py
```

**First deliverable stops before model fitting.** It must prove:
- the private input checksum is recorded;
- IDs and scheduled waves are unique; baseline outcomes present;
- `response` agrees with outcome observation;
- baseline covariates are invariant within participant;
- age processing is frozen; baseline count agrees with the month-0 count (or
  discrepancies are tabulated);
- the chosen overflow state is justified from the raw state support;
- the response frame contains only information available before each predicted wave;
- no participant crosses CV folds.

Once these hold, the real-data fit is a controlled statistical experiment rather
than an ad hoc application.
