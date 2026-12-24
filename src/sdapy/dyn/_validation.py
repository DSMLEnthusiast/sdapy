"""Input validation for dynamical-system operations."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..core._validation import MatrixInput, PositiveIntegerInput


@dataclass(frozen=True)
class TimeInput:
    values: ArrayLike
    uniform: bool = False

    def validate(self) -> NDArray[np.float64]:
        """Return increasing 1D float ``values``, enforcing ``uniform`` if set."""
        result = np.asarray(self.values, dtype=float)
        if result.ndim != 1 or len(result) < 2 or not np.isfinite(result).all():
            raise ValueError(
                "time must be a finite 1D array with at least two samples."
            )
        steps = np.diff(result)
        if np.any(steps <= 0):
            raise ValueError("time must be strictly increasing.")
        if self.uniform:
            # Large timestamps (e.g. epoch seconds) have coarse floating-point steps.
            resolution = 2 * np.spacing(np.max(np.abs(result)))
            if not np.allclose(steps, steps.mean(), rtol=1e-5, atol=resolution):
                raise ValueError(
                    "Derivative estimation requires uniformly sampled time."
                )
        return result


@dataclass(frozen=True)
class DerivativeInputs:
    time: ArrayLike
    signals: ArrayLike
    order: int
    window_length: int
    polyorder: int

    def validate(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Check the time, signals, and smoothing fields; return time and signals."""
        PositiveIntegerInput(self.order, "order").validate()
        if self.order not in (1, 2):
            raise ValueError("order must be 1 or 2.")
        PositiveIntegerInput(self.window_length, "window_length").validate()
        PositiveIntegerInput(self.polyorder, "polyorder").validate()
        if self.window_length % 2 != 1 or not (
            self.order <= self.polyorder < self.window_length
        ):
            raise ValueError(
                "window_length must be odd and order <= polyorder < window_length."
            )
        t = TimeInput(self.time, uniform=True).validate()
        x = MatrixInput(self.signals, "signals").validate()
        if len(x) != len(t):
            raise ValueError("time and signals must have the same number of samples.")
        if len(t) <= self.window_length:
            raise ValueError("Need more samples than window_length.")
        return t, x


@dataclass(frozen=True)
class ModelFitSelection:
    selection: str
    validation_data: tuple[ArrayLike, ArrayLike] | None
    validation_inputs: ArrayLike | None

    def validate(self) -> None:
        """Check selection mode and validation-data fields; return None."""
        if self.selection not in ("stlsq", "forward"):
            raise ValueError("selection must be 'stlsq' or 'forward'.")
        if self.selection == "stlsq" and (
            self.validation_data is not None or self.validation_inputs is not None
        ):
            raise ValueError("validation data is only used for forward selection.")
        if self.selection == "forward" and (
            not isinstance(self.validation_data, (tuple, list))
            or len(self.validation_data) != 2
        ):
            raise ValueError(
                "Forward selection requires validation_data=(time, signals)."
            )


@dataclass(frozen=True)
class ModelFitInputs:
    inputs: ArrayLike
    n_samples: int

    def validate(self) -> NDArray[np.float64]:
        """Return 2D float ``inputs`` after checking against ``n_samples``."""
        forcing = MatrixInput(self.inputs, "inputs").validate()
        if len(forcing) != self.n_samples:
            raise ValueError("inputs and time must have the same sample count.")
        return forcing


@dataclass(frozen=True)
class ModelValidationInputs:
    n_states: int
    validation_states: int
    n_inputs: int
    n_samples: int
    inputs: ArrayLike | None

    def validate(self) -> NDArray[np.float64] | None:
        """Check validation state and forcing dimensions; return forcing or None."""
        if self.validation_states != self.n_states:
            raise ValueError("Training and validation state counts must match.")
        if self.n_inputs:
            if self.inputs is None:
                raise ValueError("Forced models require validation_inputs.")
            forcing = MatrixInput(self.inputs, "validation_inputs").validate()
            if forcing.shape != (self.n_samples, self.n_inputs):
                raise ValueError("validation_inputs has the wrong shape.")
            return forcing
        if self.inputs is not None:
            raise ValueError("validation_inputs requires training inputs.")
        return None


@dataclass(frozen=True)
class PredictionInputs:
    signals: ArrayLike
    velocities: ArrayLike | None
    inputs: ArrayLike | None
    n_states: int
    order: int
    n_inputs: int

    def validate(self) -> list[NDArray[np.float64]]:
        """Check model and prediction fields; return state, velocity, and input blocks.

        Velocity and input blocks are present only when required by the model.
        """
        x = MatrixInput(self.signals, "signals").validate()
        if x.shape[1] != self.n_states:
            raise ValueError("signals has the wrong number of state variables.")
        blocks = [x]
        if self.order == 2:
            if self.velocities is None:
                raise ValueError("velocities are required for an order-two model.")
            v = MatrixInput(self.velocities, "velocities").validate()
            if v.shape != x.shape:
                raise ValueError("velocities must have the same shape as signals.")
            blocks.append(v)
        elif self.velocities is not None:
            raise ValueError("velocities are only accepted for order-two models.")
        if self.n_inputs:
            if self.inputs is None:
                raise ValueError("inputs are required for this forced model.")
            forcing = MatrixInput(self.inputs, "inputs").validate()
            if forcing.shape != (len(x), self.n_inputs):
                raise ValueError("inputs has the wrong sample count or variable count.")
            blocks.append(forcing)
        elif self.inputs is not None:
            raise ValueError("This model was fitted without inputs.")
        return blocks


@dataclass(frozen=True)
class InitialConditions:
    initial_state: ArrayLike
    initial_velocity: ArrayLike | None
    n_states: int
    order: int

    def validate(self) -> NDArray[np.float64]:
        """Validate and combine the physical initial conditions."""
        initial = np.asarray(self.initial_state, dtype=float)
        if initial.shape != (self.n_states,) or not np.isfinite(initial).all():
            raise ValueError("initial_state must be a finite vector of state values.")
        if self.order == 2:
            velocity = np.asarray(self.initial_velocity, dtype=float)
            if velocity.shape != initial.shape or not np.isfinite(velocity).all():
                raise ValueError(
                    "initial_velocity must be a finite vector matching initial_state."
                )
            initial = np.concatenate((initial, velocity))
        elif self.initial_velocity is not None:
            raise ValueError("initial_velocity is only accepted for order-two models.")
        return initial


@dataclass(frozen=True)
class SimulationInputs:
    time: ArrayLike
    initial_state: ArrayLike
    initial_velocity: ArrayLike | None
    inputs: Callable[[float], ArrayLike] | None
    n_states: int
    order: int
    n_inputs: int

    def validate(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Check simulation fields; return time and initial state including velocity."""
        t = TimeInput(self.time).validate()
        initial = InitialConditions(
            self.initial_state, self.initial_velocity, self.n_states, self.order
        ).validate()
        if self.n_inputs and not callable(self.inputs):
            raise ValueError("Forced simulations require an inputs(time) callable.")
        if not self.n_inputs and self.inputs is not None:
            raise ValueError("This model was fitted without inputs.")
        return t, initial
