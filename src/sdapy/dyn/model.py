"""Explicit ODE discovery and forward trajectory validation."""

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

from ..core import (
    PolynomialLibrary,
    forward_select,
    sequential_threshold_least_squares,
)
from ._validation import (
    ModelFitInputs,
    ModelFitSelection,
    ModelValidationInputs,
    PredictionInputs,
    SimulationInputs,
)
from .calibration import CalibrationResult, _calibrate
from .differentiation import estimate_derivatives


class SparseODE:
    """Discover x' = f(x, u) or x'' = f(x, x', u) using polynomial sparsity.

    Signals and inputs use rows for time and columns for variables. Smoothing
    is applied to measured states, not to known forcing inputs.
    """

    def __init__(
        self,
        *,
        order: int = 1,
        degree: int = 3,
        threshold: float = 0.05,
        alpha: float = 1e-8,
        window_length: int = 21,
        polyorder: int = 3,
        include_bias: bool = True,
        selection: str = "stlsq",
        condition_limit: float = 50.0,
        min_improvement: float = 0.05,
        max_terms: int | None = None,
    ):
        """Configure an ODE model; initialization returns None.

        Args:
            order: Highest state derivative to discover (1 or 2).
            degree: Maximum polynomial feature degree.
            threshold: Dimensionless STLSQ coefficient threshold.
            alpha: Ridge strength used during STLSQ selection.
            window_length: Odd smoothing window length.
            polyorder: Local smoothing polynomial degree.
            include_bias: Whether the feature library includes an intercept.
            selection: Selection method, ``"stlsq"`` or ``"forward"``.
            condition_limit: Maximum condition number for forward selection.
            min_improvement: Required relative validation MSE decrease.
            max_terms: Forward-selection term limit, excluding the intercept.
        """
        self.order = order
        self.degree = degree
        self.threshold = threshold
        self.alpha = alpha
        self.window_length = window_length
        self.polyorder = polyorder
        self.include_bias = include_bias
        self.selection = selection
        self.condition_limit = condition_limit
        self.min_improvement = min_improvement
        self.max_terms = max_terms

    def fit(
        self,
        time: ArrayLike,
        signals: ArrayLike,
        *,
        inputs: ArrayLike | None = None,
        validation_data: tuple[ArrayLike, ArrayLike] | None = None,
        validation_inputs: ArrayLike | None = None,
    ) -> "SparseODE":
        """Fit after removing smoothing-window edges from regression.

        For order two, pass positions only: velocities are estimated internally.
        For order one, pass all measured state variables. Forward selection
        requires independently split raw ``validation_data=(time, signals)``
        and, when fitting a forced model, ``validation_inputs``.

        Args:
            time: Uniformly sampled training times.
            signals: Measured training states, with samples in rows.
            inputs: Optional synchronized training forcing measurements.
            validation_data: Independent raw (time, signals) for forward selection.
            validation_inputs: Synchronized validation forcing, when applicable.

        Returns:
            This fitted model.
        """
        ModelFitSelection(self.selection, validation_data, validation_inputs).validate()
        estimate = estimate_derivatives(
            time,
            signals,
            order=self.order,
            window_length=self.window_length,
            polyorder=self.polyorder,
        )
        n_states = estimate.derivatives[0].shape[1]
        # The highest derivative is the target, never a candidate feature.
        blocks = list(estimate.derivatives[: self.order])
        names = [f"x{i}" for i in range(n_states)]
        if self.order == 2:
            names += [f"d_x{i}" for i in range(n_states)]
        n_inputs = 0
        if inputs is not None:
            forcing = ModelFitInputs(inputs, len(estimate.time)).validate()
            n_inputs = forcing.shape[1]
            blocks.append(forcing)
            names += [f"u{i}" for i in range(n_inputs)]
        library = PolynomialLibrary(self.degree, include_bias=self.include_bias)
        candidates = library.fit_transform(np.column_stack(blocks)[estimate.interior])
        target = estimate.derivatives[self.order][estimate.interior]
        feature_names = library.get_feature_names(names)
        history = None
        if self.selection == "stlsq":
            coefficients = sequential_threshold_least_squares(
                candidates, target, threshold=self.threshold, alpha=self.alpha
            )
        else:
            # Differentiate the separate raw validation series independently to avoid
            # smoothing across the training/validation boundary.
            validation = estimate_derivatives(
                validation_data[0],
                validation_data[1],
                order=self.order,
                window_length=self.window_length,
                polyorder=self.polyorder,
            )
            val_forcing = ModelValidationInputs(
                n_states,
                validation.derivatives[0].shape[1],
                n_inputs,
                len(validation.time),
                validation_inputs,
            ).validate()
            validation_blocks = list(validation.derivatives[: self.order])
            if val_forcing is not None:
                validation_blocks.append(val_forcing)
            validation_candidates = library.transform(
                np.column_stack(validation_blocks)[validation.interior]
            )
            result = forward_select(
                candidates,
                target,
                validation_candidates,
                validation.derivatives[self.order][validation.interior],
                feature_names=feature_names,
                bias_index=0 if self.include_bias else None,
                condition_limit=self.condition_limit,
                min_improvement=self.min_improvement,
                max_terms=self.max_terms,
            )
            coefficients = result.coefficients
            history = result.histories
        self.library_ = library
        self.coef_ = coefficients
        self.feature_names_ = feature_names
        self.n_states_ = n_states
        self.n_inputs_ = n_inputs
        self.order_ = self.order
        self.derivative_estimate_ = estimate
        self.selection_history_ = history
        return self

    def _check_fitted(self) -> None:
        """Check this model's fitted state; return None or raise RuntimeError."""
        if not hasattr(self, "coef_"):
            raise RuntimeError("Fit the ODE model first.")

    def predict(
        self,
        signals: ArrayLike,
        *,
        velocities: ArrayLike | None = None,
        inputs: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """Predict the highest derivative, not a future state.

        Order-two models require velocities supplied by the caller.

        Args:
            signals: State values, with samples in rows.
            velocities: State velocities for an order-two model.
            inputs: Synchronized forcing for a model fitted with inputs.

        Returns:
            Highest derivative estimates, shaped (samples, states).
        """
        self._check_fitted()
        blocks = PredictionInputs(
            signals, velocities, inputs, self.n_states_, self.order_, self.n_inputs_
        ).validate()
        with np.errstate(over="raise", invalid="raise"):
            prediction = self.library_.transform(np.column_stack(blocks)) @ self.coef_
        if not np.isfinite(prediction).all():
            raise ValueError("Derivative prediction produced nonfinite values.")
        return prediction

    def equations(self, *, precision: int = 5) -> list[str]:
        """Return equations with coefficients formatted to ``precision`` digits."""
        self._check_fitted()
        equations = []
        for column in range(self.n_states_):
            terms = [
                f"{coefficient:+.{precision}g}*{name}"
                for name, coefficient in zip(
                    self.feature_names_, self.coef_[:, column], strict=True
                )
                if coefficient != 0
            ]
            rhs = " ".join(terms).lstrip("+") if terms else "0"
            lhs = f"d_x{column}/dt" if self.order_ == 1 else f"d2_x{column}/dt2"
            equations.append(f"{lhs} = {rhs}")
        return equations

    def calibrate(
        self,
        time: ArrayLike,
        signals: ArrayLike,
        *,
        initial_state: ArrayLike,
        measurement_covariance: ArrayLike,
        state_prior_covariance: ArrayLike,
        coefficient_prior_variance: float,
        initial_velocity: ArrayLike | None = None,
        validation_inputs: ArrayLike | None = None,
        process_covariance_rate: ArrayLike = 0.0,
        method: str = "RK45",
        rtol: float = 1e-7,
        max_step: float = np.inf,
    ) -> CalibrationResult:
        """Tune only fitted nonzero coefficients using an augmented EKF.

        Use validation data separate from discovery and final testing. The
        initial conditions are the prior at ``time[0]``; the EKF assimilates
        measurements starting at the second sample, so the first measurement
        may be used for initialization without counting it twice.

        ``signals`` contains raw states (positions only for order two).
        ``initial_velocity`` is required for order two. For a forced model,
        ``validation_inputs`` contains aligned forcing samples, interpolated
        linearly between times.

        Covariance arguments are full matrices or scalar multiples of the
        identity. The measurement covariance describes observed signals;
        the state prior and process covariance describe the physical state
        (positions then velocities for order two). Process covariance is a
        continuous-time rate (state units squared per unit time). The
        coefficient prior variance is per active coefficient in its original
        units; coefficient process noise is zero.

        ``method``, ``rtol``, and ``max_step`` are passed to SciPy's
        ``solve_ivp`` for each interval between samples. Absolute tolerances
        follow the current uncertainty and are not configurable. Consider an
        implicit method such as ``"LSODA"`` for stiff dynamics.

        Returns a calibrated copy and diagnostics. The original model is not
        changed. Filtered states are not open-loop test predictions.
        """
        self._check_fitted()
        return _calibrate(
            self,
            time,
            signals,
            initial_state,
            initial_velocity,
            validation_inputs,
            measurement_covariance,
            state_prior_covariance,
            coefficient_prior_variance,
            process_covariance_rate,
            method,
            rtol,
            max_step,
        )

    def simulate(
        self,
        time: ArrayLike,
        initial_state: ArrayLike,
        *,
        initial_velocity: ArrayLike | None = None,
        inputs: Callable[[float], ArrayLike] | None = None,
        rtol: float = 1e-7,
        atol: float = 1e-9,
        max_step: float | None = None,
        method: str = "RK45",
    ) -> NDArray[np.float64]:
        """Integrate from initial conditions and return states (samples, states).

        For forced models, ``inputs(t)`` must return a vector of known inputs.
        An order-two simulation returns positions, not the augmented velocities.

        Args:
            time: Increasing time points at which to return states.
            initial_state: Initial state vector.
            initial_velocity: Initial velocity vector for an order-two model.
            inputs: Callable returning forcing at a given time, if required.
            rtol: Relative tolerance for the ODE integrator.
            atol: Absolute tolerance for the ODE integrator.
            max_step: Largest integrator step. By default, forced models use the
                largest gap in ``time`` and unforced models have no limit. Set
                it below the duration of any forcing event shorter than that gap.
            method: SciPy ``solve_ivp`` method. Implicit methods such as
                ``"LSODA"`` or ``"Radau"`` suit stiff dynamics.

        Returns:
            Simulated states, shaped (samples, states).
        """
        self._check_fitted()
        t, initial = SimulationInputs(
            time,
            initial_state,
            initial_velocity,
            inputs,
            self.n_states_,
            self.order_,
            self.n_inputs_,
        ).validate()
        if max_step is None:
            max_step = float(np.diff(t).max()) if self.n_inputs_ else np.inf
        elif not max_step > 0:
            raise ValueError("max_step must be positive.")

        # Evaluate only active terms. Short terms are padded with a trailing 1.
        active = np.flatnonzero(self.coef_.any(axis=1))
        weights = self.coef_[active]
        padding = len(initial) + self.n_inputs_
        factors = np.full((len(active), self.library_.degree), padding)
        for row, index in enumerate(active):
            term = self.library_.terms_[index]
            factors[row, : len(term)] = term

        def rhs(at: float, state: NDArray[np.float64]) -> NDArray[np.float64]:
            """Return the augmented state derivative at time ``at`` for ``state``."""
            forcing = ()
            if inputs is not None:
                forcing = np.asarray(inputs(at), dtype=float).ravel()
                if len(forcing) != self.n_inputs_:
                    raise ValueError("inputs(time) returned the wrong variable count.")
            values = np.concatenate((state, forcing, (1.0,)))
            with np.errstate(over="raise", invalid="raise"):
                highest = np.prod(values[factors], axis=1) @ weights
            if not np.isfinite(values).all() or not np.isfinite(highest).all():
                raise ValueError("Simulation encountered nonfinite values.")
            if self.order_ == 1:
                return highest
            return np.concatenate((state[self.n_states_ :], highest))

        solution = solve_ivp(
            rhs,
            (t[0], t[-1]),
            initial,
            method=method,
            t_eval=t,
            rtol=rtol,
            atol=atol,
            max_step=max_step,
        )
        if not solution.success:
            raise RuntimeError(f"ODE integration failed: {solution.message}")
        if not np.isfinite(solution.y).all():
            raise RuntimeError("ODE integration produced nonfinite states.")
        return solution.y[: self.n_states_].T
