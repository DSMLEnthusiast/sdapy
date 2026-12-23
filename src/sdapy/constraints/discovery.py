"""Discover directed relations between independently observed quantities."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..core import ForwardSelectionResult, PolynomialLibrary, forward_select
from ..core._validation import MatrixInput


class CandidateLibrary(Protocol):
    """Interface for candidate libraries fitted on training observations."""

    def fit(self, values: ArrayLike) -> "CandidateLibrary":
        """Fit the library using training observations."""
        ...

    def transform(self, values: ArrayLike) -> NDArray[np.float64]:
        """Compute candidate terms for observations."""
        ...

    def get_feature_names(self, names: list[str] | None = None) -> tuple[str, ...]:
        """Name candidate terms using input variable names."""
        ...


@dataclass(frozen=True)
class ConstraintResult:
    """Candidate relations and diagnostics, with coefficients in original units."""

    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    selection: ForwardSelectionResult

    @property
    def coefficients(self) -> NDArray[np.float64]:
        """Return coefficients with one row per feature and column per target."""
        return self.selection.coefficients


def _names(
    names: list[str] | tuple[str, ...] | None, count: int, prefix: str
) -> tuple[str, ...]:
    result = tuple(f"{prefix}{i}" for i in range(count)) if names is None else names
    if (
        isinstance(result, str)
        or len(result) != count
        or any(not isinstance(name, str) or not name for name in result)
        or len(set(result)) != count
    ):
        raise ValueError(f"{prefix} names must contain {count} unique nonempty names.")
    return tuple(result)


def _terms(
    library: CandidateLibrary, values: NDArray[np.float64], name: str
) -> NDArray[np.float64]:
    terms = MatrixInput(library.transform(values), name).validate()
    if len(terms) != len(values):
        raise ValueError(f"{name} must have one row per observation.")
    return terms


def find_constraints(
    features: ArrayLike,
    targets: ArrayLike,
    *,
    validation_features: ArrayLike,
    validation_targets: ArrayLike,
    feature_library: CandidateLibrary | None = None,
    target_library: CandidateLibrary | None = None,
    feature_names: list[str] | tuple[str, ...] | None = None,
    target_names: list[str] | tuple[str, ...] | None = None,
    bias_index: int | None = None,
    condition_limit: float = 50.0,
    min_improvement: float = 0.05,
    max_terms: int | None = None,
) -> ConstraintResult:
    """Fit candidate Y terms as sparse functions of candidate X terms.

    Training and independent validation observations must be supplied for both
    sides. Each library is fitted on training data and then applied unchanged
    to validation data. The defaults use linear terms without an intercept.
    For a library with an all-ones feature, set ``bias_index`` explicitly.
    Recovered relations are hypotheses, not proof of a physical law.
    """
    x = MatrixInput(features, "features").validate()
    y = MatrixInput(targets, "targets").validate()
    x_val = MatrixInput(validation_features, "validation_features").validate()
    y_val = MatrixInput(validation_targets, "validation_targets").validate()
    if len(x) != len(y) or len(x_val) != len(y_val):
        raise ValueError("features and targets must have matching sample counts.")
    if x.shape[1] != x_val.shape[1] or y.shape[1] != y_val.shape[1]:
        raise ValueError("Training and validation variable counts must match.")
    x_names = _names(feature_names, x.shape[1], "x")
    y_names = _names(target_names, y.shape[1], "y")

    if feature_library is not None and feature_library is target_library:
        raise ValueError("Use separate feature and target library instances.")
    x_library = (
        feature_library
        if feature_library is not None
        else PolynomialLibrary(degree=1, include_bias=False)
    )
    y_library = (
        target_library
        if target_library is not None
        else PolynomialLibrary(degree=1, include_bias=False)
    )
    x_library.fit(x)
    y_library.fit(y)
    x_terms = _terms(x_library, x, "feature terms")
    x_val_terms = _terms(x_library, x_val, "validation feature terms")
    y_terms = _terms(y_library, y, "target terms")
    y_val_terms = _terms(y_library, y_val, "validation target terms")
    candidate_names = _names(
        x_library.get_feature_names(list(x_names)), x_terms.shape[1], "feature"
    )
    target_term_names = _names(
        y_library.get_feature_names(list(y_names)), y_terms.shape[1], "target"
    )
    selection = forward_select(
        x_terms,
        y_terms,
        x_val_terms,
        y_val_terms,
        feature_names=candidate_names,
        bias_index=bias_index,
        condition_limit=condition_limit,
        min_improvement=min_improvement,
        max_terms=max_terms,
    )
    return ConstraintResult(candidate_names, target_term_names, selection)
