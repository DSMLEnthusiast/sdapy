# SDAPy

The Python distribution is `sdapy`. Dynamics tools live in `sdapy.dyn`, shared
selection and candidate libraries in `sdapy.core`, and directed constraint
discovery in `sdapy.constraints`. The old `dynasparse` import namespace is not
included: update legacy imports and migrate serialized objects separately.

Denoise engineering time series and discover sparse, explicit first- or
second-order ordinary differential equations (ODEs).

This is an initial implementation of the SINDy approach (sparse identification
of nonlinear dynamics), not a guarantee of the unique physical law behind data.

## Installation

SDAPy supports Linux only and requires Python 3.11 or later. It is not tested on
Windows or macOS.

```bash
python -m pip install sdapy
```

## Development with Pixi

New to the codebase? Start with the [developer architecture guide](https://github.com/DSMLEnthusiast/sdapy/blob/main/docs/developer-guide.md).

Install [Pixi](https://pixi.sh), then from this directory:

```bash
pixi install
pixi run test
pixi run lint
pixi run format-check
pixi run example
pixi run build
```

`pyproject.toml` contains both standard Python package metadata and Pixi
configuration. Pixi manages Python 3.12 and scientific dependencies independently
of system Python. Keep `pixi.lock` under version control for reproducible
environments. The lock targets Linux x86-64.

To install from a source checkout without Pixi (Python 3.11+):

```bash
python -m pip install .
```

Use an isolated environment rather than installing scientific packages into
an OS-managed Python installation.

### Run the notebook examples

From the repository root, run `pixi run --locked notebooks` to open Jupyter
Notebook in [`examples/notebooks/`](https://github.com/DSMLEnthusiast/sdapy/tree/main/examples/notebooks/). Open a notebook and
select **Run > Run All Cells**. The examples generate their own data and use
assertions to check the results; no downloads are needed to run their cells.
Jupyter is part of the Pixi development environment, not a dependency of the
installed `sdapy` package.

The [constraint discovery notebook](https://github.com/DSMLEnthusiast/sdapy/blob/main/examples/notebooks/constraint_discovery.ipynb)
adds Gaussian measurement noise to synthetic targets and checks held-out error
against the noise scale rather than requiring exact recovery.

For **VS Code**, install the Jupyter extension and register a named kernel
from the repository root:

```bash
pixi run --locked notebook-kernel
```

In the notebook, choose **Select Kernel > Select Another Kernel > Jupyter
Kernel**, then select **Python (SDAPy Pixi)**. If it does not appear right
away, run **Developer: Reload Window** and reopen the picker. Registration
is per user and stores the checkout's absolute Python path; rerun the
command if you move the checkout or want to use another copy.

To run all notebooks without a browser or modifying the source notebooks:

```bash
pixi run --locked jupyter nbconvert --to notebook --execute --stdout \
  --ExecutePreprocessor.kernel_name=python3 \
  examples/notebooks/*.ipynb > /dev/null
```

GitHub Actions runs the locked checks, example, and notebooks on pull requests
and pushes to `main`. It also tests the built wheel on Python 3.11 with the
minimum supported dependencies and on Python 3.13 with the latest ones.

### Publish a release

Update `version` in `pyproject.toml` and merge it to `main`. To rehearse, run the
**Release** workflow manually from the Actions tab, which uploads to TestPyPI.
Then publish a GitHub release tagged `v<version>` to upload to PyPI. Each index
needs a trusted publisher for `release.yml`, using the environment `testpypi` or
`pypi`. An uploaded version cannot be replaced; fixes need a new version number.

## Discover an equation

```python
import numpy as np
from sdapy.dyn import SparseODE

t = np.linspace(0, 10, 1001)
x = 2 * np.exp(-0.7 * t)

model = SparseODE(order=1, degree=3, window_length=31)
model.fit(t, x)
print(model.equations())  # approximately: d_x0/dt = -0.7*x0

# Validate on a different initial condition, not just training derivatives.
t_test = np.linspace(0, 4, 401)
prediction = model.simulate(t_test, initial_state=[1.0])
```

For second-order discovery, supply measured positions, not concatenated
position/velocity states:

```python
model = SparseODE(order=2, degree=3, window_length=101, polyorder=5, threshold=0.05)
model.fit(t, measured_positions)
print(model.equations())  # e.g. x'' = -4*x - 0.4*x'
positions = model.simulate(t_test, initial_state=[1.0], initial_velocity=[0.0])
```

Here `measured_positions` is your measurement array sampled at `t`; see
`examples/damped_oscillator.py` for a complete runnable noisy example.

For multiple signals, use arrays shaped `(n_samples, n_signals)`. A single
signal may also be a 1D array. Returned predictions always have two dimensions.
For first-order discovery, supply all measured state variables.

### Tune a discovered ODE on separate validation data

Fit on training data to choose the equation terms, then use a separate
validation trajectory to tune just those terms. `calibrate()` uses an
extended Kalman filter and returns a calibrated copy; it does not change the
original fit or replace derivative estimation during discovery.

```python
calibration = model.calibrate(
    validation_time,
    validation_positions,
    initial_state=[0.8],
    initial_velocity=[0.0],  # Omit for a first-order model.
    measurement_covariance=0.002**2,
    state_prior_covariance=1e-6,
    coefficient_prior_variance=0.01,
)
prediction = calibration.model.simulate(
    test_time, initial_state=[1.0], initial_velocity=[0.0]
)
```

Supply raw validation states (positions only for order two) and known
initial conditions. For a forced model, pass synchronized `validation_inputs`
and provide the usual forcing callable to `simulate()`. Set covariance
values in the units of the model and measurements. Integration tolerances
follow the current uncertainty, so results do not depend on the choice of
signal units. A singular (positive semidefinite) `process_covariance_rate` is
allowed. Calibration cannot
recover omitted terms, and weakly excited data may not determine active
coefficients reliably.

If discovery uses forward selection, its selection-validation data must be
separate from the calibration data. Reserve a third batch for open-loop
testing; EKF-filtered validation states used measurement corrections and
are not test predictions. See the [ODE notebook](https://github.com/DSMLEnthusiast/sdapy/blob/main/examples/notebooks/ode_recovery.ipynb).

## Discover a candidate mass balance

The same condition-limited forward selector used by `SparseODE` can fit a
chosen measured quantity from other measured quantities. For example:

```python
import numpy as np
from sdapy.constraints import find_constraints

rng = np.random.default_rng(42)
flows = rng.uniform(1, 10, size=(400, 3))
outflow = flows[:, 0] + flows[:, 1] - flows[:, 2]
result = find_constraints(
    flows[:200],
    outflow[:200],
    validation_features=flows[200:],
    validation_targets=outflow[200:],
    feature_names=["in1", "in2", "out1"],
    target_names=["out2"],
    min_improvement=0,
)
print(result.feature_names, result.target_names)
print(result.coefficients[:, 0])  # approximately [1, 1, -1]
print(result.selection.histories[0])
```

In real data, split independent experiments before fitting and reserve a
separate final test set. `feature_library` and `target_library` can use
different candidate terms; each must provide `fit`, `transform`, and
`get_feature_names`. Both default to linear terms without an intercept. To
fit an intercept, supply a feature library with an all-ones term and specify
its `bias_index` (for example `PolynomialLibrary(degree=1, include_bias=True)`
with `bias_index=0`). The condition limit applies to normalized predictor
terms, not to the full balance equation. Selection is directed: the caller
chooses the target, and implicit null-space discovery is not supported.

These are statistical candidate relations, not proofs of conservation:
inspect validation errors and condition diagnostics, consider measurement
noise, units and operating conditions, and test the proposed balance on
independent data. Do not put a target or derived copies of it into its
predictor library; doing so creates a trivial relation.

### Search for multiple constraints

`discover_constraints` searches each raw Y column as a target, using the
other raw Y columns and the X candidate library as predictors:

```python
import numpy as np
from sdapy.constraints import discover_constraints

# Synthetic data: C = A + B and D = A - B.
rng = np.random.default_rng(42)
X_train = rng.normal(size=(200, 2))
X_validation = rng.normal(size=(200, 2))
Y_train = np.column_stack(
    (X_train[:, 0] + X_train[:, 1], X_train[:, 0] - X_train[:, 1])
)
Y_validation = np.column_stack(
    (X_validation[:, 0] + X_validation[:, 1], X_validation[:, 0] - X_validation[:, 1])
)
search = discover_constraints(
    X_train,
    Y_train,
    validation_features=X_validation,
    validation_targets=Y_validation,
    feature_names=["A", "B"],
    target_names=["C", "D"],
    min_validation_r2=0.99,
    max_validation_rmse=[0.1, 0.1],
)
for constraint in search.constraints:
    print(constraint.expression, constraint.validation_r2, constraint.validation_rmse)
    if constraint.simplified_expression is not None:
        print("Simplified:", constraint.simplified_expression)
for attempt in search.attempts:
    print(attempt.target, attempt.status, attempt.history.selected_features)
```

For real data, use separately acquired validation experiments when possible.
Both acceptance limits are required. RMSE is in each target's units; supply a
scalar or one limit per target. R² compares the validation error with a
constant-mean prediction and is undefined for constant validation targets:
those attempts report `undefined_r2`. Near-constant targets can make R²
unstable. Pick limits based on measurement noise and the application, not
the example values.

The search performs condition-limited forward selection, refits its support
using sequentially thresholded least squares (`sparse_threshold`), and checks
both limits again. With a `bias_index`, the threshold applies to centered data,
so a large target offset does not hide real terms; the intercept is never
thresholded and may be small but nonzero on noisy data. After each validated relation, it excludes the last retained
term, resumes from the remaining prefix, and repeats. Exclusions accumulate;
the first failed validation stops that target's search. This is a finite
greedy heuristic, not an exhaustive search, so it can miss constraints.
`attempts` and `stop_reasons` report selection and rejection outcomes.

Relations are compared in a common coefficient basis scaled by training
column RMS values. `independence_tolerance` controls numerical rank: near
dependencies and measurement noise can change the number reported. This
assesses algebraic independence of fitted coefficients, not physical
independence or causation.

Each result includes its original-unit coefficients and a SymPy `expression`.
Polynomial libraries produce symbolic monomials; other custom-library terms
are treated as named symbols. The optional `simplified_expression` uses
rational coefficients bounded by `max_denominator` and is returned only if
it passes both validation limits and remains independent of previously reported
expressions. Its validation scores and
`simplification_status` are retained even when simplification fails. A neat
expression is not proof of an exact relation; inspect units and uncertainties.

Selection, sparsification, acceptance, and symbolic simplification all use the
validation set. Reserve a further independent test set to evaluate the final
relations. The current search uses raw Y predictors only and cannot prevent a
target from being duplicated or encoded in X; the caller must avoid leakage.

## What is searched?

1. Savitzky-Golay local polynomial fits estimate the denoised signal and its
   derivatives directly, rather than repeatedly differencing noisy samples.
2. The candidate library enumerates **all polynomial monomials up to a chosen
   total degree**, including cross-variable products and an optional constant.
   First-order models use states `x0`, `x1`, etc. Second-order models additionally
   use estimated velocities `d_x0`, `d_x1`, etc. Known inputs are `u0`, `u1`, etc.
3. Sequentially thresholded least squares (STLSQ) selects sparse terms separately
   for each derivative target. Features and targets are RMS-normalized for
   selection; reported coefficients retain original measurement units. The
   threshold applies to normalized coefficients, not raw coefficients. Ridge
   regularizes selection; the final retained support is refitted without ridge.
4. `simulate` integrates the discovered equation for independent validation.

The highest derivative is **only a target**, never a candidate feature. This
avoids trivial identities such as `x'' = x''`. There is no finite search over
"all possible functions": nonpolynomial functions, implicit relations,
PDE discovery, and general nonlinear constraint discovery are not included yet.

The lower-level `estimate_derivatives`, `PolynomialLibrary`, and
`sequential_threshold_least_squares` functions are also public.
`estimate_derivatives(...).derivatives[k]` returns derivative order `k`
(zero means smoothed signal). `.interior` identifies the boundary-trimmed
slice used in model fitting.

`model.coef_` has shape `(n_candidate_terms, n_signals)` and rows correspond
to `model.feature_names_`. `model.predict(signals, velocities=..., inputs=...)`
returns the highest derivative, **not** future states; velocities are required
only for second-order models.

## Forward feature selection

As an alternative to the default STLSQ, `selection="forward"` adds one term at a
time. It fits each candidate on the training trajectory, checks the condition
number of the trial feature set, and selects the candidate with the greatest
relative improvement in validation derivative MSE:

```python
import numpy as np
from sdapy.dyn import SparseODE

t = np.linspace(0, 5, 501)
train = 2.0 * np.exp(-0.7 * t)
validation = 1.3 * np.exp(-0.7 * t)  # independently acquired trajectory

model = SparseODE(
    selection="forward",
    degree=2,
    window_length=31,
    condition_limit=50,
    min_improvement=0.05,
).fit(t, train, validation_data=(t, validation))

print(model.equations())
history = model.selection_history_[0]  # one history per derivative target
print(history.selected_features, history.condition_history, history.stop_reason)
for round_ in history.rounds:
    for trial in round_.trials:
        print(trial.feature_set, trial.condition_number, trial.rejection_reason)
```

`condition_limit=50` is a hard limit on the normalized correlation-matrix
condition number when an intercept is fitted, or the normalized uncentered
Gram-matrix condition number otherwise. It is the square of the corresponding
normalized design-matrix condition number. The default `min_improvement=0.05`
requires a **strictly greater than 5%** relative decrease in validation MSE;
`max_terms=None` sets no explicit term limit. These choices are configurable,
not universal physical thresholds. The intercept is fitted separately and
doesn't count toward `max_terms`.

Each history includes the ordered selected features and condition history, the
final validation MSE, and the stop reason. Each round records its baseline
MSE and every candidate's feature set, condition number, validation MSE,
relative improvement, and rejection reason. `inf` denotes a singular,
unusable, or insufficient-sample trial. A trial's rejection reason is `None`
only when it was selected. In contrast, `selection_history_` is `None` for
STLSQ. The lower-level `forward_select` function accepts already constructed
training and validation feature matrices and targets.

Split raw data **before** calling `fit`: pass a separate raw validation
trajectory through `validation_data=(time, signals)`. Use independent
experiments when possible. For a single trajectory, split into contiguous
blocks with a gap of at least half the smoothing window on each side; smoothing
and derivative estimation happen independently for each supplied block. The
caller is responsible for ensuring the datasets are independent and for
keeping a final test set separate from selection and hyperparameter tuning.
For forced models, pass `validation_inputs` alongside training `inputs`.

Forward selection is greedy: a hard condition limit can reject a physically
real term correlated with an already-selected term. Inspect the complete
history, test different thresholds and experiments, and evaluate both
derivatives and simulated trajectories on unseen data.

## Known forcing inputs

Pass synchronized measurements as `model.fit(t, x, inputs=u)`. Inputs enter the
polynomial library but are not differentiated or smoothed. For simulation,
provide a function returning the input vector at any requested time:

```python
model.fit(t, x, inputs=np.sin(t))
prediction = model.simulate(
    t_test, initial_state=[1.0], inputs=lambda time: [np.sin(time)]
)
```

For forced models, the integrator step is limited to the largest gap in the
requested times by default, so it does not step over longer forcing events. If
the forcing has pulses shorter than that gap, set `max_step` below the pulse
duration. Smaller steps make simulation slower.

For stiff dynamics, where the default explicit solver needs very small steps,
pass a SciPy `solve_ivp` method such as `method="LSODA"` to `simulate()` or
`calibrate()`. `calibrate()` also accepts `rtol` and `max_step`.

## Assumptions and limitations

- Finite, strictly increasing, uniformly sampled training times are required.
  Irregular grids, missing values, and duplicate timestamps are rejected;
  clean/resample them explicitly before fitting. Large timestamps such as epoch
  seconds are accepted within floating-point resolution, but times relative to
  the start are more precise.
- A smoothing window must be odd, larger than the local polynomial order,
  and shorter than the dataset. The local polynomial order must be at least
  the derivative order. Half a window is excluded at each end during fitting.
- Choose window length in **physical time**, relative to the fastest dynamics
  you need to preserve. Larger windows reduce noise but can erase transients.
  Second derivatives are particularly sensitive to noise.
- There must be at least as many retained samples as candidate terms.
  Polynomial libraries grow combinatorially with signals, inputs, and degree.
- Highly correlated terms, insufficient excitation, unmeasured states,
  outliers, and high noise can produce wrong or nonunique equations. A zero
  target yields zero coefficients; removing every term from a nonzero target
  emits a warning. A nonconverged selection also emits a warning, as do
  linearly dependent STLSQ terms, whose coefficients are not unique. Nearly
  dependent terms can still be unstable without a warning.
- Tune window length, degree, and threshold using separate trajectories or
  held-out time intervals. Smoothing uses neighboring samples: split raw data
  **before** smoothing to prevent train/validation leakage.
- Check coefficient stability, derivative errors, and forward simulations on
  held-out data. Good regression fit alone does not establish a physical law.
- There is no automatic units checking, stability enforcement, hyperparameter
  selection, or physical-constraint enforcement. Models can extrapolate poorly
  or become unstable; integration failures are raised, not hidden.

## Background

Brunton, Proctor, and Kutz (2016), *Discovering governing equations from data
by sparse identification of nonlinear dynamical systems*,
[PNAS, DOI: 10.1073/pnas.1517384113](https://doi.org/10.1073/pnas.1517384113).

## License

SDAPy is released under the [MIT License](https://github.com/DSMLEnthusiast/sdapy/blob/main/LICENSE).
