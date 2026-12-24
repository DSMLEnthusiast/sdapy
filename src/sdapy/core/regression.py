"""Sequentially thresholded least squares with dimensionless thresholds."""

import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import RegressionInputs


def _column_rms(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return one root-mean-square value per column of the input matrix."""
    maximum = np.max(np.abs(values), axis=0)
    scaled = values / np.where(maximum > 0, maximum, 1.0)
    return maximum * np.sqrt(np.mean(scaled**2, axis=0))


def sequential_threshold_least_squares(
    features: ArrayLike,
    targets: ArrayLike,
    *,
    threshold: float = 0.05,
    alpha: float = 1e-8,
    max_iter: int = 100,
) -> NDArray[np.float64]:
    """Return coefficients with shape (n_terms, n_targets).

    Columns and targets are RMS-normalized before thresholding, making the
    threshold dimensionless. Ridge stabilizes selection; a final unregularized
    refit removes ridge bias on retained terms. Removed terms cannot re-enter.
    Linearly dependent retained terms emit a ``RuntimeWarning``: the returned
    minimum-norm coefficients are then only one of many equally good fits.

    Args:
        features: Candidate matrix, with samples in rows.
        targets: Target matrix or vector with the same sample count.
        threshold: Minimum absolute normalized coefficient to retain a term.
        alpha: Nonnegative ridge regularization strength during selection.
        max_iter: Maximum support-selection iterations per target.

    Returns:
        Coefficients in original units, with one column per target.
    """
    x, y = RegressionInputs(features, targets, threshold, alpha, max_iter).validate()
    x_scale = _column_rms(x)
    y_scale = _column_rms(y)
    nonzero = x_scale > 0
    safe_x_scale = np.where(nonzero, x_scale, 1.0)
    safe_y_scale = np.where(y_scale > 0, y_scale, 1.0)
    normalized_x = x / safe_x_scale
    normalized_y = y / safe_y_scale
    coefficients = np.zeros((x.shape[1], y.shape[1]))
    for column in range(y.shape[1]):
        active = nonzero.copy()
        if y_scale[column] == 0:
            continue
        for _ in range(max_iter):
            if not active.any():
                break
            design = normalized_x[:, active]
            response = normalized_y[:, column]
            if alpha:
                # Augmenting least squares applies ridge regularization without X.T @ X.
                design = np.vstack((design, np.sqrt(alpha) * np.eye(active.sum())))
                response = np.concatenate((response, np.zeros(active.sum())))
            fitted = np.linalg.lstsq(design, response, rcond=None)[0]
            retained = np.abs(fitted) >= threshold
            if retained.all():
                break
            active[np.flatnonzero(active)[~retained]] = False
        else:
            warnings.warn(
                "Sparse support did not converge within max_iter.",
                RuntimeWarning,
                stacklevel=2,
            )
        if active.any():
            # Refit the selected support without ridge to reduce coefficient bias.
            fitted, _, rank, _ = np.linalg.lstsq(
                normalized_x[:, active], normalized_y[:, column], rcond=None
            )
            coefficients[active, column] = fitted
            if rank < active.sum():
                warnings.warn(
                    f"Retained terms for target {column} are linearly dependent; "
                    "their coefficients are not unique.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        else:
            warnings.warn(
                f"Threshold removed all candidate terms for target {column}.",
                RuntimeWarning,
                stacklevel=2,
            )
    coefficients *= safe_y_scale[None, :] / safe_x_scale[:, None]
    if not np.isfinite(coefficients).all():
        raise ValueError("Regression produced nonfinite coefficients.")
    return coefficients
