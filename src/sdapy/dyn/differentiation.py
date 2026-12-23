"""Local polynomial smoothing and differentiation on uniform time grids."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import savgol_filter

from ._validation import DerivativeInputs


@dataclass(frozen=True)
class DerivativeEstimate:
    """Smoothed signals and derivatives; every array has shape (samples, signals)."""

    time: NDArray[np.float64]
    derivatives: tuple[NDArray[np.float64], ...]
    interior: slice


def estimate_derivatives(
    time: ArrayLike,
    signals: ArrayLike,
    *,
    order: int = 2,
    window_length: int = 21,
    polyorder: int = 3,
) -> DerivativeEstimate:
    """Estimate orders 0 through ``order`` directly from local polynomial fits.

    Order zero is the denoised signal. ``interior`` excludes half a smoothing
    window at each boundary, where differentiation is less reliable.

    Args:
        time: Strictly increasing, uniformly sampled time vector.
        signals: Measured values, with samples in rows.
        order: Highest derivative order to estimate (1 or 2).
        window_length: Odd Savitzky-Golay window size.
        polyorder: Local polynomial degree, at least ``order``.

    Returns:
        The time vector, derivatives from order zero upward, and interior slice.
    """
    t, x = DerivativeInputs(time, signals, order, window_length, polyorder).validate()
    dt = float(np.diff(t).mean())
    derivatives = tuple(
        savgol_filter(
            x, window_length, polyorder, deriv=k, delta=dt, axis=0, mode="interp"
        )
        for k in range(order + 1)
    )
    if not all(np.isfinite(values).all() for values in derivatives):
        raise ValueError("Derivative estimation produced nonfinite values.")
    # Edge estimates use asymmetric polynomial fits and are excluded from regression.
    half_window = window_length // 2
    return DerivativeEstimate(t.copy(), derivatives, slice(half_window, -half_window))
