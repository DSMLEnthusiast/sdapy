# Plan: forward term selection with a collinearity limit

**Status:** first version implemented in `src/sdapy/core/feature_selection.py`
and available through `SparseODE(selection="forward")`. The plan below records
the design rationale; see the README for the implemented API.

The initial configuration uses a condition limit of 50, a minimum relative
validation-MSE improvement of 0.05, and no explicit maximum term count. Every
candidate trial and selected support is recorded for further collinearity
analysis. The implementation uses NumPy/SciPy and does not add scikit-learn.
Term swaps remain a possible future extension.

## Goal

Offer an alternative to sequentially thresholded least squares (STLSQ): build
an equation one term at a time, rejecting additions that make the selected
terms too collinear. Keep STLSQ as the default and allow comparison on the same
data, candidate library, and validation splits.

This is a **feature-selection method**: it chooses candidate equation terms.
Least-squares regression then estimates their coefficients. Neither step
independently establishes the true governing equation.

This can improve interpretability and coefficient stability, but collinearity
alone is not evidence that a term is physically irrelevant. Correlated terms
may both be genuine; limited excitation can make it impossible to distinguish
them from one trajectory. A well-conditioned model can still be wrong.

## Proposed algorithm

The method operates on each target derivative independently:

1. Split raw trajectories into training, selection-validation, and final test
   sets **before** smoothing or differentiation. Prefer separate trajectories
   or experiments. For a single trajectory, use contiguous blocks and leave
   gaps at least half the smoothing window on each side of a boundary.
2. Construct the existing polynomial library and derivative estimates for
   each split independently. Fit all preprocessing statistics on training
   data only. Preserve the existing exclusion of derivative-window boundaries.
3. Begin with no nonconstant terms. If `include_bias=True`, fit an intercept
   from the start; otherwise do not fit one. Use the resulting baseline to
   evaluate additions. A fitted intercept may legitimately be zero.
4. For every candidate not yet selected, fit the current terms plus that
   candidate on the training data. Reject additions whose normalized design is
   rank deficient or exceeds the condition limit described below.
5. From admissible candidates, choose the one with the largest reduction in
   **selection-validation derivative mean squared error**. Break exact ties
   deterministically using library order. Add it only if its improvement
   exceeds a configurable minimum; recompute candidates after each addition.
6. Stop when no admissible candidate improves validation error enough, a
   configurable term limit is reached, or no candidates remain. Report why
   selection stopped and why candidates were rejected.
7. Refit the selected terms on training data and return coefficients in the
   existing `(n_candidate_terms, n_targets)` layout, with zeros for unselected
   terms. Keep the final test set untouched until evaluation. Assess both
   derivative error and forward simulation on held-out trajectories.

This is **greedy forward selection**, not exhaustive search. Rejecting a
collinear candidate preserves the existing selected term; it does not prove
the rejected term is inferior. A later extension could evaluate replacing an
already selected term, but must compare validation error and conditioning
before accepting the replacement. Different correlated supports should be
reported as ambiguous rather than presented as uniquely identified physics.

## Condition-number definition

Raw covariance matrices depend on measurement units. The constant library
column also has zero variance, so including it in centered covariance makes
that matrix singular even when there is no real multicollinearity.

Proposed check for a trial support, using **training data only**:

- If fitting an intercept, center each nonconstant selected column using its
  training mean, then divide by its training standard deviation. Exclude the
  constant column from this diagnostic. This detects collinearity after
  accounting for the intercept and corresponds to the correlation matrix.
- Without an intercept, do not center: scale each selected column by its
  training RMS and check the uncentered normalized Gram matrix. Centering in
  this case would change the model and can hide dependencies.
- Reject zero or numerically negligible scale columns; detect rank deficiency
  and treat it as an infinite condition number. Define a numeric tolerance and
  report it. An empty nonconstant support has no conditioning restriction;
  one nonzero normalized column has condition number 1.
- Compute singular values of the normalized design `Z` directly rather than
  explicitly forming its covariance or Gram matrix. For full column rank,
  `condition(Z.T @ Z / n) = condition(Z) ** 2`. The proposed user-facing
  threshold applies to this **squared** value: with an intercept it is the
  condition number of the correlation matrix; without one it is that of the
  uncentered normalized Gram matrix. The threshold must be at least 1.
- Centering consumes one degree of freedom: require enough training rows for
  the trial support, and apply the rank check even if sample counts suffice.
  Avoid normal equations for coefficient fitting; use a stable least-squares
  solver.

For example, a correlation-matrix limit of `10_000` is equivalent to a
normalized-design limit of `100`. This is an illustration, **not** a
universal default: sensitivity to the threshold needs to be measured.

If centering is used internally for fitting, transform coefficients back to
the original polynomial features and intercept. Apply the training-derived
transformation unchanged to validation data. Check predictions against an
equivalent direct fit in original units.

## Proposed integration

- Add a separate forward-selection routine in
  `src/sdapy/core/feature_selection.py`. Accept explicit training and
  selection-validation matrices and targets; avoid hidden random splits.
- Design an opt-in selector in `SparseODE` without changing current STLSQ
  behavior or the shape and naming of `coef_`, `feature_names_`, predictions,
  equations, and simulations. The existing `fit` interface has no validation
  input; design an explicit interface that prevents smoothing leakage.
- Expose the condition limit, minimum validation improvement, and maximum
  selected terms; record per-target selected features, condition values,
  candidate rejection reasons, validation scores, and stop reasons.
- Support known inputs and multiple independent derivative targets. Surface
  invalid thresholds, mismatched data, insufficient samples, nonfinite
  measurements, solver failures, and empty or singular supports explicitly.
- Decide whether to use scikit-learn for least squares and pipeline utilities
  or reuse NumPy/SciPy. Scikit-learn's generic forward selector does not by
  itself enforce this condition-number rule or prevent time-series leakage.
  Any new dependency must be reflected in `pyproject.toml` and `pixi.lock`.

## Validation plan

- Recover known sparse first- and second-order equations, including a nonlinear
  derivative interaction and known forcing, with held-out initial conditions.
- Use duplicate, nearly duplicate, and multi-column dependent features to
  check rank detection, condition limits, diagnostics, and deterministic ties.
- Check scale invariance under unit changes and the squared relationship
  between correlation/Gram and design condition numbers.
- Test intercept-enabled and intercept-free models, including a necessary
  constant, constant or zero candidate columns, and the empty-support baseline.
- Verify that a genuinely predictive but collinear term can be rejected, and
  document that the resulting model may omit real physics.
- Test multiple targets, too few samples, zero targets, no improvement,
  invalid thresholds, and validation sets with mismatched dimensions.
- Verify that validation statistics never enter preprocessing or training
  fits, and that splitting occurs before smoothing. Use a final test set not
  used to choose terms, thresholds, or smoothing settings.
- Compare against STLSQ using the same datasets and splits: selected supports,
  coefficient stability across noise seeds and trajectories, conditioning,
  held-out derivative error, and forward-trajectory error. No method is assumed
  to win universally.

## Further evaluation and decisions

1. Select the condition-number threshold after sensitivity experiments, not
   solely by convention.
2. Choose the validation-improvement rule and maximum term count; small
   validation sets and noisy derivatives can lead to overfitting.
3. Decide whether forward-only selection is sufficient or whether term swaps
   should be part of the initial implementation.
4. Choose the validation-data API and whether scikit-learn is worth adding.
