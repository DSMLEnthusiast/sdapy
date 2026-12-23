"""Forward selection with validation error and collinearity diagnostics."""

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._conditioning import matrix_condition, normalize_columns
from ._validation import ForwardSelectionInputs


@dataclass(frozen=True)
class FeatureTrial:
    """Diagnostic for one attempted addition to a selected feature set."""

    feature: str
    feature_set: tuple[str, ...]
    condition_number: float
    validation_mse: float | None
    relative_improvement: float | None
    rejection_reason: str | None


@dataclass(frozen=True)
class SelectionRound:
    """All candidate trials and the feature selected in one round."""

    selected_before: tuple[str, ...]
    baseline_validation_mse: float
    trials: tuple[FeatureTrial, ...]
    selected_feature: str | None


@dataclass(frozen=True)
class TargetSelection:
    """Selection history for one target, in selection order."""

    selected_features: tuple[str, ...]
    condition_history: tuple[float, ...]
    validation_mse: float
    stop_reason: str
    rounds: tuple[SelectionRound, ...]


@dataclass(frozen=True)
class ForwardSelectionResult:
    """Coefficients in original units and a history for each target."""

    coefficients: NDArray[np.float64]
    histories: tuple[TargetSelection, ...]


def forward_select(
    features: ArrayLike,
    targets: ArrayLike,
    validation_features: ArrayLike,
    validation_targets: ArrayLike,
    *,
    feature_names: list[str] | tuple[str, ...] | None = None,
    bias_index: int | None = None,
    condition_limit: float = 50.0,
    min_improvement: float = 0.05,
    max_terms: int | None = None,
    initial_features: tuple[str, ...] = (),
    excluded_features: tuple[str, ...] = (),
) -> ForwardSelectionResult:
    """Select features independently for each target using validation MSE.

    ``bias_index`` identifies an optional all-ones intercept column. The
    condition limit applies to the correlation matrix when an intercept is
    fitted, otherwise to the RMS-normalized Gram matrix. All centering and
    scaling statistics come from the training features.

    Args:
        features: Training candidate matrix, with samples in rows.
        targets: Training targets, one column per target.
        validation_features: Candidate matrix from independent validation data.
        validation_targets: Validation targets corresponding to validation rows.
        feature_names: Optional unique name for each candidate column.
        bias_index: Index of the all-ones intercept column, if present.
        condition_limit: Maximum allowed normalized Gram-matrix condition number.
        min_improvement: Required strict relative decrease in validation MSE.
        max_terms: Maximum number of non-intercept terms, or None for no limit.
        initial_features: Ordered features to retain before continuing selection.
        excluded_features: Features that must not be selected.

    Returns:
        Coefficients in original units and a selection history for each target.
    """
    x, y, x_val, y_val, names = ForwardSelectionInputs(
        features,
        targets,
        validation_features,
        validation_targets,
        feature_names,
        bias_index,
        condition_limit,
        min_improvement,
        max_terms,
    ).validate()

    for label, features_ in (
        ("initial_features", initial_features),
        ("excluded_features", excluded_features),
    ):
        if (
            isinstance(features_, str)
            or any(not isinstance(name, str) or name not in names for name in features_)
            or len(set(features_)) != len(features_)
        ):
            raise ValueError(f"{label} must contain unique known feature names.")
        if bias_index is not None and names[bias_index] in features_:
            raise ValueError(f"{label} must not include the bias column.")
    if set(initial_features) & set(excluded_features):
        raise ValueError("Initial and excluded features must be disjoint.")
    if max_terms is not None and len(initial_features) > max_terms:
        raise ValueError("initial_features cannot exceed max_terms.")
    initial = [names.index(name) for name in initial_features]
    excluded = {names.index(name) for name in excluded_features}
    selector = _ForwardSelector.from_features(
        x, x_val, names, bias_index, condition_limit, min_improvement, max_terms
    )
    coefficients = np.zeros((x.shape[1], y.shape[1]))
    histories: list[TargetSelection] = []
    for column in range(y.shape[1]):
        coefficients[:, column], history = selector.select_target(
            y[:, column], y_val[:, column], initial, excluded
        )
        histories.append(history)
    return ForwardSelectionResult(coefficients, tuple(histories))


@dataclass(frozen=True)
class _Candidate:
    index: int
    mse: float
    condition: float
    coefficients: NDArray[np.float64]


@dataclass(frozen=True)
class _ForwardSelector:
    normalized: NDArray[np.float64]
    normalized_val: NDArray[np.float64]
    means: NDArray[np.float64]
    scales: NDArray[np.float64]
    usable: NDArray[np.bool_]
    names: tuple[str, ...]
    bias_index: int | None
    condition_limit: float
    min_improvement: float
    max_terms: int | None

    @classmethod
    def from_features(
        cls,
        x: NDArray[np.float64],
        x_val: NDArray[np.float64],
        names: tuple[str, ...],
        bias_index: int | None,
        condition_limit: float,
        min_improvement: float,
        max_terms: int | None,
    ) -> "_ForwardSelector":
        """Normalize training ``x`` and ``x_val`` using training statistics.

        ``names``, ``bias_index``, and the three limits configure subsequent
        selection. Return a selector containing the normalized data and options.
        """
        # Center only with an intercept, using training statistics for both datasets.
        normalized, means, safe_scales, usable = normalize_columns(
            x, center=bias_index is not None
        )
        normalized_val, _, _, _ = normalize_columns(
            x_val,
            center=bias_index is not None,
            reference=x,
        )
        return cls(
            normalized,
            normalized_val,
            means,
            safe_scales,
            usable,
            names,
            bias_index,
            condition_limit,
            min_improvement,
            max_terms,
        )

    def select_target(
        self,
        response: NDArray[np.float64],
        validation_response: NDArray[np.float64],
        initial: list[int],
        excluded: set[int],
    ) -> tuple[NDArray[np.float64], TargetSelection]:
        """Select terms for both responses.

        Return coefficients and selection history.
        """
        intercept = float(response.mean()) if self.bias_index is not None else 0.0
        current_mse = _mse(
            validation_response, np.full(len(validation_response), intercept)
        )
        coefficients = np.zeros(len(self.names))
        if self.bias_index is not None:
            coefficients[self.bias_index] = intercept
        selected = list(initial)
        conditions: list[float] = []
        rounds: list[SelectionRound] = []

        for end in range(1, len(selected) + 1):
            condition, reason = self._condition(selected[:end])
            if reason is not None:
                raise ValueError(f"Initial features are not admissible: {reason}.")
            conditions.append(condition)
        if selected:
            weights = np.linalg.lstsq(
                self.normalized[:, selected], response - intercept, rcond=None
            )[0]
            coefficients = self._original_coefficients(selected, weights, intercept)
            current_mse = _mse(
                validation_response,
                intercept + self.normalized_val[:, selected] @ weights,
            )

        while True:
            if self.max_terms is not None and len(selected) >= self.max_terms:
                stop_reason = "max_terms"
                break
            remaining = [
                i
                for i in range(len(self.names))
                if i != self.bias_index and i not in selected and i not in excluded
            ]
            if not remaining:
                stop_reason = "no_candidates"
                break
            round_, best, no_admissible = self._select_round(
                remaining,
                selected,
                response,
                validation_response,
                intercept,
                current_mse,
            )
            rounds.append(round_)
            if best is None:
                stop_reason = (
                    "no_admissible_candidates"
                    if no_admissible
                    else "no_sufficient_improvement"
                )
                break
            selected.append(best.index)
            conditions.append(best.condition)
            current_mse = best.mse
            coefficients = best.coefficients
        history = TargetSelection(
            tuple(self.names[i] for i in selected),
            tuple(conditions),
            current_mse,
            stop_reason,
            tuple(rounds),
        )
        return coefficients, history

    def _select_round(
        self,
        remaining: list[int],
        selected: list[int],
        response: NDArray[np.float64],
        validation_response: NDArray[np.float64],
        intercept: float,
        current_mse: float,
    ) -> tuple[SelectionRound, _Candidate | None, bool]:
        """Evaluate remaining indices against selected indices and target responses.

        ``intercept`` and ``current_mse`` define the baseline. Return round
        diagnostics, the best candidate or None, and whether none was admissible.
        """
        trials: list[FeatureTrial] = []
        best: _Candidate | None = None
        for index in remaining:
            support = [*selected, index]
            trial, weights = self._evaluate_candidate(
                support, response, validation_response, intercept, current_mse
            )
            if (
                weights is not None
                and trial.validation_mse is not None
                and trial.relative_improvement is not None
                and trial.validation_mse < (best.mse if best else current_mse)
                and trial.relative_improvement > self.min_improvement
            ):
                best = _Candidate(
                    index,
                    trial.validation_mse,
                    trial.condition_number,
                    self._original_coefficients(support, weights, intercept),
                )
            trials.append(trial)

        no_admissible = all(trial.rejection_reason is not None for trial in trials)
        best_name = self.names[best.index] if best is not None else None
        marked_trials = tuple(
            self._mark_trial(trial) if trial.feature != best_name else trial
            for trial in trials
        )
        return (
            SelectionRound(
                tuple(self.names[i] for i in selected),
                current_mse,
                marked_trials,
                best_name,
            ),
            best,
            no_admissible,
        )

    def _evaluate_candidate(
        self,
        support: list[int],
        response: NDArray[np.float64],
        validation_response: NDArray[np.float64],
        intercept: float,
        current_mse: float,
    ) -> tuple[FeatureTrial, NDArray[np.float64] | None]:
        """Score a support against the responses and intercept/MSE baseline.

        Return trial diagnostics and normalized weights, or None for rejected trials.
        """
        index = support[-1]
        condition, reason = self._condition(support)
        score = None
        improvement = None
        weights = None
        if reason is None:
            weights = np.linalg.lstsq(
                self.normalized[:, support], response - intercept, rcond=None
            )[0]
            prediction = intercept + self.normalized_val[:, support] @ weights
            score = _mse(validation_response, prediction)
            improvement = (
                (current_mse - score) / current_mse if current_mse > 0 else 0.0
            )
        return (
            FeatureTrial(
                self.names[index],
                tuple(self.names[i] for i in support),
                condition,
                score,
                improvement,
                reason,
            ),
            weights,
        )

    def _condition(self, support: list[int]) -> tuple[float, str | None]:
        """Return the support's Gram condition number and any rejection reason."""
        if not self.usable[support[-1]]:
            return float("inf"), "zero_or_negligible_scale"
        if len(support) + (self.bias_index is not None) > len(self.normalized):
            return float("inf"), "insufficient_samples"
        design = self.normalized[:, support]
        condition, reason = matrix_condition(design)
        if reason == "rank_deficient":
            return float("inf"), "rank_deficient"
        return (
            condition,
            "condition_limit" if condition > self.condition_limit else None,
        )

    def _original_coefficients(
        self, support: list[int], weights: NDArray[np.float64], intercept: float
    ) -> NDArray[np.float64]:
        """Convert support weights and intercept into a full original-unit vector."""
        fitted = np.zeros(len(self.names))
        fitted[support] = weights / self.scales[support]
        if self.bias_index is not None:
            fitted[self.bias_index] = intercept - self.means[support] @ fitted[support]
        if not np.isfinite(fitted).all():
            raise ValueError("Feature selection produced nonfinite coefficients.")
        return fitted

    def _mark_trial(self, trial: FeatureTrial) -> FeatureTrial:
        """Return a nonwinning trial with a rejection reason."""
        reason = trial.rejection_reason or (
            "insufficient_improvement"
            if trial.relative_improvement is not None
            and trial.relative_improvement <= self.min_improvement
            else "not_best_improvement"
        )
        return replace(trial, rejection_reason=reason)


def _mse(actual: NDArray[np.float64], predicted: NDArray[np.float64]) -> float:
    """Return mean squared error between actual and predicted target arrays."""
    with np.errstate(over="raise", invalid="raise"):
        result = float(np.mean((actual - predicted) ** 2))
    if not np.isfinite(result):
        raise ValueError("Validation MSE is nonfinite.")
    return result
