"""Fixed-support coefficient calibration on independent trajectories."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp
from scipy.linalg import cho_factor, cho_solve

from ..core._validation import MatrixInput
from ._validation import InitialConditions, ModelValidationInputs, TimeInput

if TYPE_CHECKING:
    from .model import SparseODE


@dataclass(frozen=True)
class CalibrationResult:
    """Calibrated model and EKF diagnostics in original units.

    ``filtered_states`` includes the initial prior and, for order two, stores
    position columns followed by velocity columns. ``innovations`` starts at
    the second sample. ``coefficient_std`` matches the shape of ``model.coef_``
    and is zero for excluded terms.
    """

    model: SparseODE
    filtered_states: NDArray[np.float64]
    innovations: NDArray[np.float64]
    coefficient_std: NDArray[np.float64]


def _covariance(
    value: ArrayLike, size: int, name: str, *, allow_zero: bool = False
) -> NDArray[np.float64]:
    matrix = np.asarray(value, dtype=float)
    if matrix.ndim == 0:
        matrix = np.diag(np.full(size, matrix))
    if (
        matrix.shape != (size, size)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix, matrix.T, atol=0)
    ):
        raise ValueError(f"{name} must be a finite symmetric ({size}, {size}) matrix.")
    matrix = matrix / 2 + matrix.T / 2
    if allow_zero:
        eigenvalues = np.linalg.eigvalsh(matrix)
        # Singular matrices can have slightly negative eigenvalues from rounding.
        tolerance = size * np.finfo(float).eps * np.max(np.abs(eigenvalues))
        if np.any(np.diag(matrix) < 0) or eigenvalues[0] < -tolerance:
            raise ValueError(f"{name} must be positive semidefinite.")
    else:
        try:
            np.linalg.cholesky(matrix)
        except np.linalg.LinAlgError as error:
            raise ValueError(f"{name} must be positive definite.") from error
    return matrix


def _absolute_tolerances(covariance: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return packed mean and covariance tolerances relative to current uncertainty."""
    deviations = np.sqrt(np.maximum(np.diag(covariance), np.finfo(float).tiny))
    return 1e-7 * np.concatenate((deviations, np.outer(deviations, deviations).ravel()))


class _AugmentedDynamics:
    def __init__(
        self,
        model: SparseODE,
        active_terms: NDArray[np.intp],
        active_outputs: NDArray[np.intp],
    ):
        self.n_outputs = model.n_states_
        self.n_physical = model.order_ * model.n_states_
        self.outputs = active_outputs + (self.n_physical - self.n_outputs)
        self.parameters = self.n_physical + np.arange(len(active_terms))
        powers = np.zeros((len(active_terms), model.library_.n_features_in_), dtype=int)
        for i, index in enumerate(active_terms):
            np.add.at(powers[i], list(model.library_.terms_[index]), 1)
        self.powers = powers
        self.derivatives = np.maximum(
            powers[:, None, :] - np.eye(self.n_physical, powers.shape[1], dtype=int), 0
        )

    def evaluate(
        self, mean: NDArray[np.float64], forcing: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        physical = mean[: self.n_physical]
        weights = mean[self.n_physical :]
        values = np.concatenate((physical, forcing))
        terms = np.prod(values**self.powers, axis=1)
        gradients = self.powers[:, : self.n_physical] * np.prod(
            values**self.derivatives, axis=2
        )
        rate = np.zeros_like(mean)
        jacobian = np.zeros((len(mean), len(mean)))
        if self.n_physical == 2 * self.n_outputs:
            rate[: self.n_outputs] = physical[self.n_outputs :]
            jacobian[: self.n_outputs, self.n_outputs : self.n_physical] = np.eye(
                self.n_outputs
            )
        np.add.at(rate, self.outputs, terms * weights)
        np.add.at(
            jacobian[:, : self.n_physical], self.outputs, gradients * weights[:, None]
        )
        jacobian[self.outputs, self.parameters] = terms
        return rate, jacobian


def _calibrate(
    model: SparseODE,
    time: ArrayLike,
    signals: ArrayLike,
    initial_state: ArrayLike,
    initial_velocity: ArrayLike | None,
    validation_inputs: ArrayLike | None,
    measurement_covariance: ArrayLike,
    state_prior_covariance: ArrayLike,
    coefficient_prior_variance: float,
    process_covariance_rate: ArrayLike,
    method: str,
    rtol: float,
    max_step: float,
) -> CalibrationResult:
    times = TimeInput(time).validate()
    observations = MatrixInput(signals, "signals").validate()
    if len(observations) != len(times):
        raise ValueError("time and signals must have the same number of samples.")
    n = model.n_states_
    inputs = ModelValidationInputs(
        n, observations.shape[1], model.n_inputs_, len(times), validation_inputs
    ).validate()
    initial = InitialConditions(
        initial_state, initial_velocity, n, model.order_
    ).validate()
    terms, outputs = np.nonzero(model.coef_)
    if not len(terms):
        raise ValueError("Calibration requires at least one active coefficient.")
    if not np.isfinite(coefficient_prior_variance) or coefficient_prior_variance <= 0:
        raise ValueError("coefficient_prior_variance must be finite and positive.")
    if not np.isfinite(rtol) or rtol <= 0:
        raise ValueError("rtol must be finite and positive.")
    if not max_step > 0:
        raise ValueError("max_step must be positive.")
    physical_size = len(initial)
    mean = np.concatenate((initial, model.coef_[terms, outputs]))
    size = len(mean)
    covariance = np.eye(size) * coefficient_prior_variance
    covariance[:physical_size, :physical_size] = _covariance(
        state_prior_covariance, physical_size, "state_prior_covariance"
    )
    process = np.zeros_like(covariance)
    process[:physical_size, :physical_size] = _covariance(
        process_covariance_rate,
        physical_size,
        "process_covariance_rate",
        allow_zero=True,
    )
    measurement = _covariance(measurement_covariance, n, "measurement_covariance")
    dynamics = _AugmentedDynamics(model, terms, outputs)
    identity = np.eye(size)
    states = np.empty((len(times), physical_size))
    states[0] = initial
    innovations = np.empty((len(times) - 1, n))
    empty_inputs = np.empty(0)

    def rhs(at: float, packed: NDArray[np.float64], i: int) -> NDArray[np.float64]:
        forcing = empty_inputs
        if inputs is not None:
            fraction = (at - times[i]) / (times[i + 1] - times[i])
            forcing = (1 - fraction) * inputs[i] + fraction * inputs[i + 1]
        rate, jacobian = dynamics.evaluate(packed[:size], forcing)
        # Propagate the linearized covariance along the nonlinear mean.
        linear = jacobian @ packed[size:].reshape((size, size))
        return np.concatenate((rate, (linear + linear.T + process).ravel()))

    for i, (start, end) in enumerate(zip(times[:-1], times[1:], strict=True)):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                prediction = solve_ivp(
                    rhs,
                    (start, end),
                    np.concatenate((mean, covariance.ravel())),
                    t_eval=[end],
                    args=(i,),
                    method=method,
                    rtol=rtol,
                    atol=_absolute_tolerances(covariance),
                    max_step=max_step,
                )
                if not prediction.success:
                    raise RuntimeError(prediction.message)
                final = prediction.y[:, -1]
                mean = final[:size]
                covariance = final[size:].reshape((size, size))
                covariance = covariance / 2 + covariance.T / 2
                innovation = observations[i + 1] - mean[:n]
                innovation_covariance = covariance[:n, :n] + measurement
                gain = cho_solve(cho_factor(innovation_covariance), covariance[:n]).T
                mean = mean + gain @ innovation
                correction = identity.copy()
                correction[:, :n] -= gain
                covariance = (
                    correction @ covariance @ correction.T + gain @ measurement @ gain.T
                )
                covariance = covariance / 2 + covariance.T / 2
            if not np.isfinite(mean).all() or not np.isfinite(covariance).all():
                raise RuntimeError("EKF produced nonfinite values.")
        except (FloatingPointError, RuntimeError, np.linalg.LinAlgError) as error:
            raise RuntimeError(
                f"Calibration failed at sample {i + 1}: {error}"
            ) from error
        states[i + 1] = mean[:physical_size]
        innovations[i] = innovation

    calibrated = deepcopy(model)
    calibrated.coef_[terms, outputs] = mean[physical_size:]
    std = np.zeros_like(model.coef_)
    std[terms, outputs] = np.sqrt(np.maximum(np.diag(covariance)[physical_size:], 0))
    return CalibrationResult(calibrated, states, innovations, std)
