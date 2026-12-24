"""Shared normalization and matrix-conditioning diagnostics."""

import numpy as np
from numpy.typing import NDArray

from .regression import _column_rms


def normalize_columns(
    values: NDArray[np.float64],
    *,
    center: bool = False,
    reference: NDArray[np.float64] | None = None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.bool_],
]:
    """Normalize columns using training statistics.

    Return normalized values, means, scales, and usable-column flags.
    """
    if reference is None:
        reference = values
    if center:
        # Averaging offsets from the first row keeps constant columns exactly zero.
        origin = reference[0]
        means = origin + (reference - origin).mean(axis=0)
    else:
        means = np.zeros(values.shape[1])
    centered_reference = reference - means
    scales = _column_rms(centered_reference)
    magnitudes = np.max(np.abs(reference), axis=0)
    usable = scales > np.finfo(float).eps * magnitudes
    safe_scales = np.where(usable, scales, 1.0)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        normalized = (values - means) / safe_scales
    if not np.isfinite(normalized).all():
        raise ValueError("Matrix normalization produced nonfinite values.")
    return normalized, means, safe_scales, usable


def matrix_condition(
    design: NDArray[np.float64],
) -> tuple[float, str | None]:
    """Return squared singular-value condition and a rank diagnostic."""
    singular = np.linalg.svd(design, compute_uv=False)
    tolerance = np.finfo(float).eps * max(design.shape) * singular[0]
    if len(singular) < design.shape[1] or singular[-1] <= tolerance:
        return float("inf"), "rank_deficient"
    return float((singular[0] / singular[-1]) ** 2), None
