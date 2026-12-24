"""Sequential discovery of validated, independent directed relations."""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import sympy as sp
from numpy.typing import ArrayLike, NDArray
from sympy.core.relational import Equality

from ..core import (
    PolynomialLibrary,
    TargetSelection,
    forward_select,
    sequential_threshold_least_squares,
)
from ..core._conditioning import normalize_columns
from ..core._validation import MatrixInput, PositiveIntegerInput
from ..core.regression import _column_rms
from .discovery import CandidateLibrary, _names, _terms


@dataclass(frozen=True)
class DiscoveredConstraint:
    """A validated candidate relation, with coefficients in original units."""

    target: str
    feature_coefficients: NDArray[np.float64]
    target_coefficients: NDArray[np.float64]
    validation_rmse: float
    validation_r2: float
    expression: Equality
    simplified_expression: Equality | None
    simplified_validation_rmse: float
    simplified_validation_r2: float | None
    simplification_status: str


@dataclass(frozen=True)
class ConstraintAttempt:
    """Selection and validation diagnostics for a single search iteration.

    Status is accepted, dependent, validation_failed, undefined_r2, or no_terms.
    """

    target: str
    history: TargetSelection
    validation_rmse: float | None
    validation_r2: float | None
    status: str


@dataclass(frozen=True)
class ConstraintSearchResult:
    """Independent constraints and all attempted selections."""

    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    constraints: tuple[DiscoveredConstraint, ...]
    attempts: tuple[ConstraintAttempt, ...]
    stop_reasons: tuple[str, ...]


def _scores(
    actual: NDArray[np.float64], prediction: NDArray[np.float64]
) -> tuple[float, float | None]:
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        mse = float(np.mean((actual - prediction) ** 2))
        variance = float(np.mean((actual - actual.mean()) ** 2))
        rmse = float(np.sqrt(mse))
        r2 = 1.0 - mse / variance if variance > 0 and np.ptp(actual) > 0 else None
    if not np.isfinite(rmse) or (r2 is not None and not np.isfinite(r2)):
        raise ValueError("Validation scores are nonfinite.")
    return rmse, r2


def _sparse_refit(
    predictors: NDArray[np.float64],
    target: NDArray[np.float64],
    support: list[int],
    bias_index: int | None,
    threshold: float,
) -> NDArray[np.float64]:
    """Refit the non-bias support sparsely and return a full coefficient vector.

    With a bias, centered data are thresholded so a large offset cannot hide
    real slopes. The intercept itself is not thresholded.
    """
    coefficients = np.zeros(predictors.shape[1])
    design = predictors[:, support]
    if bias_index is None:
        coefficients[support] = sequential_threshold_least_squares(
            design, target, threshold=threshold
        )[:, 0]
        return coefficients
    normalized, means, scales, _ = normalize_columns(
        np.column_stack((design, target)), center=True
    )
    slopes = (
        sequential_threshold_least_squares(
            normalized[:, :-1], normalized[:, -1], threshold=threshold
        )[:, 0]
        * scales[-1]
        / scales[:-1]
    )
    intercept = means[-1] - means[:-1] @ slopes
    magnitude = abs(means[-1]) + np.abs(means[:-1]) @ np.abs(slopes) + scales[-1]
    if abs(intercept) <= len(target) * np.finfo(float).eps * magnitude:
        intercept = 0.0  # Indistinguishable from rounding error.
    coefficients[support] = slopes
    coefficients[bias_index] = intercept
    return coefficients


def _independent(
    vector: NDArray[np.float64],
    prior: list[NDArray[np.float64]],
    scales: NDArray[np.float64],
    tolerance: float,
) -> tuple[bool, NDArray[np.float64]]:
    weighted = vector * scales
    norm = float(np.linalg.norm(weighted))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError(
            "Constraint normalization produced a zero or nonfinite vector."
        )
    normalized = weighted / norm
    rows = np.stack([*prior, normalized])
    if rows.shape[0] > rows.shape[1]:
        return False, normalized
    singular = np.linalg.svd(rows, compute_uv=False)
    return bool(singular[-1] > tolerance * singular[0]), normalized


def _equation(
    target: sp.Symbol,
    terms: tuple[sp.Expr, ...],
    coefficients: NDArray[np.float64],
    max_denominator: int | None,
) -> tuple[Equality, NDArray[np.float64]]:
    values: list[sp.Expr] = []
    numeric = np.zeros(len(coefficients))
    for index, coefficient in enumerate(coefficients):
        if max_denominator is None:
            value = sp.Float(float(coefficient))
        else:
            fraction = Fraction(float(coefficient)).limit_denominator(max_denominator)
            value = sp.Rational(fraction.numerator, fraction.denominator)
        values.append(value)
        numeric[index] = float(value)
    expression = sp.Eq(
        target,
        sp.Add(*(c * t for c, t in zip(values, terms, strict=True))),
        evaluate=False,
    )
    return expression, numeric


def discover_constraints(
    features: ArrayLike,
    targets: ArrayLike,
    *,
    validation_features: ArrayLike,
    validation_targets: ArrayLike,
    min_validation_r2: float,
    max_validation_rmse: float | ArrayLike,
    feature_library: CandidateLibrary | None = None,
    feature_names: list[str] | tuple[str, ...] | None = None,
    target_names: list[str] | tuple[str, ...] | None = None,
    bias_index: int | None = None,
    condition_limit: float = 50.0,
    min_improvement: float = 0.05,
    max_terms: int | None = None,
    sparse_threshold: float = 0.05,
    independence_tolerance: float = 1e-8,
    max_denominator: int = 100,
) -> ConstraintSearchResult:
    """Find independent directed relations using sequential forward selection.

    Each raw Y column is a target in turn; other raw Y columns and X-derived
    terms are eligible predictors. A relation must pass both validation limits.
    After a validated relation, its last selected retained term is excluded and
    selection continues from the remaining prefix. Exclusions accumulate and
    a failed validation stops that target's search.

    ``max_validation_rmse`` is a nonnegative scalar or one value per Y column,
    in each target's units. Constant validation targets have undefined R² and
    cannot be accepted. ``sparse_threshold`` is dimensionless; with a bias, it
    applies to centered data and never removes the intercept. Independence uses
    RMS-scaled coefficients with ``independence_tolerance`` as a relative
    singular-value threshold.

    SymPy equations retain fitted coefficients. Rationalized equations use
    ``max_denominator`` and are returned separately only if they pass both
    validation limits and remain independent of earlier displayed equations.
    Results are data-dependent hypotheses; selection and validation share a
    validation set, so use a separate final test set.
    """
    x = MatrixInput(features, "features").validate()
    y = MatrixInput(targets, "targets").validate()
    x_val = MatrixInput(validation_features, "validation_features").validate()
    y_val = MatrixInput(validation_targets, "validation_targets").validate()
    if len(x) != len(y) or len(x_val) != len(y_val):
        raise ValueError("features and targets must have matching sample counts.")
    if x.shape[1] != x_val.shape[1] or y.shape[1] != y_val.shape[1]:
        raise ValueError("Training and validation variable counts must match.")
    if not np.isfinite(min_validation_r2) or min_validation_r2 > 1:
        raise ValueError("min_validation_r2 must be finite and at most 1.")
    rmse_limits = np.asarray(max_validation_rmse, dtype=float)
    if rmse_limits.ndim == 0:
        rmse_limits = np.full(y.shape[1], rmse_limits)
    if (
        rmse_limits.shape != (y.shape[1],)
        or not np.isfinite(rmse_limits).all()
        or np.any(rmse_limits < 0)
    ):
        raise ValueError(
            "max_validation_rmse must be nonnegative and finite per target."
        )
    if not np.isfinite(sparse_threshold) or sparse_threshold < 0:
        raise ValueError("sparse_threshold must be finite and nonnegative.")
    if not np.isfinite(independence_tolerance) or not 0 < independence_tolerance < 1:
        raise ValueError("independence_tolerance must be finite and in (0, 1).")
    PositiveIntegerInput(max_denominator, "max_denominator").validate()

    x_names = _names(feature_names, x.shape[1], "x")
    y_names = _names(target_names, y.shape[1], "y")
    if set(x_names) & set(y_names):
        raise ValueError("Feature and target variable names must be distinct.")
    library = (
        feature_library
        if feature_library is not None
        else PolynomialLibrary(degree=1, include_bias=False)
    )
    library.fit(x)
    x_terms = _terms(library, x, "feature terms")
    x_val_terms = _terms(library, x_val, "validation feature terms")
    term_names = _names(
        library.get_feature_names(list(x_names)), x_terms.shape[1], "feature"
    )
    if set(term_names) & set(y_names):
        raise ValueError("Feature term and target names must be distinct.")
    x_symbols = tuple(sp.Symbol(name) for name in x_names)
    y_symbols = tuple(sp.Symbol(name) for name in y_names)
    if type(library) is PolynomialLibrary:
        symbolic_x = tuple(
            sp.Mul(*(x_symbols[i] for i in term)) for term in library.terms_
        )
    else:
        symbolic_x = tuple(
            sp.Integer(1) if i == bias_index else sp.Symbol(name)
            for i, name in enumerate(term_names)
        )
    all_terms = (*symbolic_x, *y_symbols)
    scales = _column_rms(np.column_stack((x_terms, y)))
    accepted: list[DiscoveredConstraint] = []
    attempts: list[ConstraintAttempt] = []
    basis: list[NDArray[np.float64]] = []
    symbolic_basis: list[NDArray[np.float64]] = []
    stop_reasons: list[str] = []
    for target_index, target_name in enumerate(y_names):
        available_y = [i for i in range(y.shape[1]) if i != target_index]
        predictor_names = (*term_names, *(y_names[i] for i in available_y))
        predictors = np.column_stack((x_terms, y[:, available_y]))
        predictors_val = np.column_stack((x_val_terms, y_val[:, available_y]))
        symbolic_predictors = (*symbolic_x, *(y_symbols[i] for i in available_y))
        initial: tuple[str, ...] = ()
        excluded: tuple[str, ...] = ()
        while True:
            selection = forward_select(
                predictors,
                y[:, target_index],
                predictors_val,
                y_val[:, target_index],
                feature_names=predictor_names,
                bias_index=bias_index,
                condition_limit=condition_limit,
                min_improvement=min_improvement,
                max_terms=max_terms,
                initial_features=initial,
                excluded_features=excluded,
            )
            history = selection.histories[0]
            selected = history.selected_features
            if not selected:
                rmse, r2 = _scores(
                    y_val[:, target_index],
                    predictors_val @ selection.coefficients[:, 0],
                )
                status = "undefined_r2" if r2 is None else "no_terms"
                attempts.append(
                    ConstraintAttempt(target_name, history, rmse, r2, status)
                )
                stop_reasons.append(status)
                break
            support = [predictor_names.index(name) for name in selected]
            coefficients = _sparse_refit(
                predictors, y[:, target_index], support, bias_index, sparse_threshold
            )
            rmse, r2 = _scores(y_val[:, target_index], predictors_val @ coefficients)
            if r2 is None:
                status = "undefined_r2"
            elif rmse > rmse_limits[target_index] or r2 < min_validation_r2:
                status = "validation_failed"
            else:
                status = "validated"
            retained = tuple(
                name
                for name in selected
                if coefficients[predictor_names.index(name)] != 0
            )
            if status != "validated":
                attempts.append(
                    ConstraintAttempt(target_name, history, rmse, r2, status)
                )
                stop_reasons.append(status)
                break
            if not retained:
                attempts.append(
                    ConstraintAttempt(target_name, history, rmse, r2, "no_terms")
                )
                stop_reasons.append("no_terms")
                break

            full = np.zeros(len(all_terms))
            full[: len(term_names)] = coefficients[: len(term_names)]
            full[len(term_names) + target_index] = -1
            full[[len(term_names) + i for i in available_y]] = coefficients[
                len(term_names) :
            ]
            independent, normalized = _independent(
                full, basis, scales, independence_tolerance
            )
            if independent:
                raw, _ = _equation(
                    y_symbols[target_index], symbolic_predictors, coefficients, None
                )
                simple, simple_coefficients = _equation(
                    y_symbols[target_index],
                    symbolic_predictors,
                    coefficients,
                    max_denominator,
                )
                simple_rmse, simple_r2 = _scores(
                    y_val[:, target_index], predictors_val @ simple_coefficients
                )
                simple_ok = (
                    simple_r2 is not None
                    and simple_r2 >= min_validation_r2
                    and simple_rmse <= rmse_limits[target_index]
                )
                simple_status = "validation_failed"
                symbolic_vector: NDArray[np.float64] | None = None
                if simple_ok:
                    simple_full = full.copy()
                    simple_full[: len(term_names)] = simple_coefficients[
                        : len(term_names)
                    ]
                    simple_full[[len(term_names) + i for i in available_y]] = (
                        simple_coefficients[len(term_names) :]
                    )
                    simple_independent, simple_normalized = _independent(
                        simple_full, symbolic_basis, scales, independence_tolerance
                    )
                    if simple_independent:
                        simple_status = "accepted"
                        symbolic_vector = simple_normalized
                    else:
                        simple_status = "dependent"
                if symbolic_vector is None:
                    raw_independent, raw_normalized = _independent(
                        full, symbolic_basis, scales, independence_tolerance
                    )
                    if raw_independent:
                        symbolic_vector = raw_normalized
                accepted.append(
                    DiscoveredConstraint(
                        target_name,
                        full[: len(term_names)].copy(),
                        full[len(term_names) :].copy(),
                        rmse,
                        r2,
                        raw,
                        simple if simple_status == "accepted" else None,
                        simple_rmse,
                        simple_r2,
                        simple_status,
                    )
                )
                basis.append(normalized)
                if symbolic_vector is not None:
                    symbolic_basis.append(symbolic_vector)
                status = "accepted"
            else:
                status = "dependent"
            attempts.append(ConstraintAttempt(target_name, history, rmse, r2, status))
            excluded = (*excluded, retained[-1])
            initial = retained[:-1]
    return ConstraintSearchResult(
        term_names, y_names, tuple(accepted), tuple(attempts), tuple(stop_reasons)
    )
