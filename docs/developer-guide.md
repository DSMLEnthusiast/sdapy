# SDAPy developer guide

SDAPy discovers sparse equations from measured data. It has two entry points
into the same numerical toolkit: `sdapy.dyn` estimates equations of motion
from time series, and `sdapy.constraints` fits directed relations between
observed quantities. The outputs are candidate equations, not proofs that the
equations are unique or physically valid.

## Get oriented

From the repository root, install [Pixi](https://pixi.sh) and run:

```bash
pixi install --locked
pixi run --locked test
pixi run --locked example
```

The locked environment uses Python 3.12 on Linux x86-64 and installs `sdapy`
in editable mode from `src/`. The package itself supports Python 3.11+ and
depends on NumPy, SciPy, and SymPy. See the [README](../README.md#development-with-pixi)
for packaging and notebook setup.

| Area | Start here | Responsibility |
| --- | --- | --- |
| Shared numerics | [`src/sdapy/core/`](../src/sdapy/core/) | Candidate libraries, sparse regression, forward selection, and conditioning. |
| Dynamics | [`dyn/model.py`](../src/sdapy/dyn/model.py), [`dyn/differentiation.py`](../src/sdapy/dyn/differentiation.py) | Turn measured trajectories into regression data, then evaluate or simulate the fitted ODE. |
| Constraints | [`constraints/discovery.py`](../src/sdapy/constraints/discovery.py), [`constraints/search.py`](../src/sdapy/constraints/search.py) | Build directed regression problems, score candidate relations, and report independent equations. |

`dyn` and `constraints` both depend on `core`; `core` does not know about time
series or symbolic equations. The `dyn.library`, `dyn.regression`, and
`dyn.feature_selection` modules re-export the shared implementations. Change
the implementation in `core`, not in those re-export modules.

## Follow an ODE from measurements to simulation

1. `SparseODE.fit()` calls `estimate_derivatives()`. The latter uses a SciPy
   Savitzky–Golay filter on uniformly sampled state measurements. Fitting
   excludes the smoothing-window edges. Synchronized forcing inputs are not
   smoothed.
2. [`PolynomialLibrary`](../src/sdapy/core/library.py) expands states and
   optional forcing into candidate terms. For a first-order model, the target
   is velocity and the candidates use the state. For a second-order model,
   the caller supplies positions only: the candidates use positions and
   estimated velocities, and the target is acceleration.
3. The default fit uses sequentially thresholded least squares (STLSQ).
   `selection="forward"` instead uses condition-limited forward selection.
   The forward path differentiates the separate raw validation trajectory
   independently, then transforms it using the training library.
4. `predict()` evaluates the highest derivative, not a future state.
   `simulate()` integrates the fitted right-hand side with SciPy's `solve_ivp`;
   for order two it integrates position and velocity as a first-order system.

Start with the [damped oscillator example](../examples/damped_oscillator.py)
and [dynamics tests](../tests/test_discovery.py) to see how actual trajectory
error is checked separately from derivative fit.

### Optional calibration after discovery

`SparseODE.calibrate()` passes a fitted model and independent raw validation
measurements to [`dyn/calibration.py`](../src/sdapy/dyn/calibration.py). The
augmented EKF estimates the physical state and coefficients together.
It preserves the per-output support mask (excluded coefficients stay zero)
and returns a calibrated copy plus innovations, filtered states, and
coefficient uncertainty. Order-two models observe positions but estimate
velocities internally. Known synchronized inputs enter the dynamics as
linearly interpolated forcing.

The filter propagates mean and covariance between measurements using the
Jacobian of the fitted polynomial dynamics. Coefficients have constant
dynamics; the initial uncertainty allows them to change during measurement
updates. Start with the [three-batch ODE notebook](../examples/notebooks/ode_recovery.ipynb)
and [calibration tests](../tests/test_calibration.py). Keep test trajectories
out of calibration and use `simulate()` for final open-loop comparisons.

## Follow a constraint from data to an equation

- **`find_constraints`** fits a caller-chosen target or transformed target
  terms from predictors derived from `X`. The feature and target libraries
  implement `fit`, `transform`, and `get_feature_names`. Both are fitted on
  training data only, then reused on validation data. The defaults are
  linear without an intercept; callers identify an explicit bias column with
  `bias_index`.
- **`discover_constraints`** takes each raw `Y` column as a target in turn.
  Predictors are the `X` library terms and the *other* raw `Y` columns. It
  uses forward selection to find a support (the terms kept in the model),
  runs STLSQ on that support, and checks both validation RMSE and R² on the
  refitted result. After a validated fit, it excludes the last retained term
  and searches again from the remaining prefix. Exclusions accumulate, and a
  failed validation stops that target's search.
- To compare relations with different targets, `discover_constraints` puts
  each equation in a common coefficient basis with `-1` for the target.
  It uses a numerical rank check on RMS-scaled coefficient rows to filter
  dependent relations. Results include fitted SymPy equations and per-attempt
  diagnostics. A rationalized equation is optional: it must pass validation
  and an independence check of its own.

For example, `c = a + b` becomes the row `[1, 1, -1, 0]` in the
`[a, b, c, d]` basis. Multiplying held-out observations by this row checks how
far the equation is from zero; it does not fit another model. The
[constraint notebook](../examples/notebooks/constraint_discovery.ipynb)
shows why the residual is not zero once measurement noise is added.

## Understand the shared fitting code

- [`core/feature_selection.py`](../src/sdapy/core/feature_selection.py):
  `forward_select()` tries additions one term at a time for each target,
  fits candidate supports on training rows, and uses validation MSE to decide
  whether an addition is worth keeping. It rejects poorly conditioned
  supports using the condition number of the normalized **Gram matrix**,
  not the raw design matrix. Trial diagnostics explain why candidates
  were kept or rejected.
- [`core/regression.py`](../src/sdapy/core/regression.py): STLSQ uses RMS
  scaling so the threshold is dimensionless. It fits active terms with
  `numpy.linalg.lstsq`, optionally applying ridge via an augmented design,
  and drops terms with small normalized coefficients. A final unpenalized
  refit reduces shrinkage bias. Ridge alone does not select terms, and Lasso
  would replace this selection rule rather than serve as a drop-in solver.

Rows represent samples throughout. A single target can be passed as a vector;
regression coefficients are returned as `(n_terms, n_targets)` in original
units, with zeros for excluded terms. Validation influences model selection;
use an untouched test set for a final performance estimate. Neither the greedy
search nor the independence check establishes physical independence. The
package does not implement implicit null-space discovery.

## Where to make and test changes

| Change | Start with these tests |
| --- | --- |
| Candidate term order, scaling, or sparse refitting | [`test_library_regression.py`](../tests/test_library_regression.py) |
| Selection, conditioning, or trial diagnostics | [`test_feature_selection.py`](../tests/test_feature_selection.py) |
| Derivatives, forcing, prediction, or simulation | [`test_discovery.py`](../tests/test_discovery.py) |
| Constraint acceptance, independence, or symbolic output | [`test_constraints.py`](../tests/test_constraints.py) |
| Shared input validation | [`test_validation.py`](../tests/test_validation.py) |

Run a focused test while iterating, for example
`pixi run --locked test tests/test_constraints.py`. Before submitting code
changes, run `pixi run --locked test`, `pixi run --locked lint`, and
`pixi run --locked format-check`.

The [forward-selection design notes](forward-selection-plan.md) provide
algorithm background. This guide describes the implemented behavior; design
notes may also discuss future work.
