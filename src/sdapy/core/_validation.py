"""Shared validation and conversion for numerical operations."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class MatrixInput:
    values: ArrayLike
    name: str

    def validate(self) -> NDArray[np.float64]:
        """Convert ``values`` to a nonempty finite 2D float array named by ``name``."""
        result = np.asarray(self.values, dtype=float)
        if result.ndim == 1:
            result = result[:, None]
        if result.ndim != 2 or 0 in result.shape:
            raise ValueError(f"{self.name} must be a nonempty 1D or 2D array.")
        if not np.isfinite(result).all():
            raise ValueError(f"{self.name} must contain only finite values.")
        return result


@dataclass(frozen=True)
class PositiveIntegerInput:
    value: int
    name: str
    minimum: int = 1

    def validate(self) -> None:
        """Check ``value`` against ``minimum``; return None or raise using ``name``."""
        if (
            isinstance(self.value, (bool, np.bool_))
            or not isinstance(self.value, (int, np.integer))
            or self.value < self.minimum
        ):
            raise ValueError(f"{self.name} must be an integer >= {self.minimum}.")


@dataclass(frozen=True)
class RegressionInputs:
    features: ArrayLike
    targets: ArrayLike
    threshold: float
    alpha: float
    max_iter: int

    def validate(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Check regression data and options; return 2D feature and target arrays."""
        if not np.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("threshold must be finite and nonnegative.")
        if not np.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha must be finite and nonnegative.")
        PositiveIntegerInput(self.max_iter, "max_iter").validate()
        x = MatrixInput(self.features, "features").validate()
        y = MatrixInput(self.targets, "targets").validate()
        if len(x) != len(y):
            raise ValueError("features and targets must have equal sample counts.")
        if len(x) < x.shape[1]:
            raise ValueError("Need at least as many samples as candidate terms.")
        return x, y


@dataclass(frozen=True)
class ForwardSelectionInputs:
    features: ArrayLike
    targets: ArrayLike
    validation_features: ArrayLike
    validation_targets: ArrayLike
    feature_names: list[str] | tuple[str, ...] | None
    bias_index: int | None
    condition_limit: float
    min_improvement: float
    max_terms: int | None

    def validate(
        self,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        tuple[str, ...],
    ]:
        """Check data and selection options; return train/validation arrays and names.

        The returned tuple is (features, targets, validation features,
        validation targets, feature names); all arrays are 2D floats.
        """
        x = MatrixInput(self.features, "features").validate()
        y = MatrixInput(self.targets, "targets").validate()
        x_val = MatrixInput(self.validation_features, "validation_features").validate()
        y_val = MatrixInput(self.validation_targets, "validation_targets").validate()
        if len(x) != len(y) or len(x_val) != len(y_val):
            raise ValueError("features and targets must have matching sample counts.")
        if x.shape[1] != x_val.shape[1] or y.shape[1] != y_val.shape[1]:
            raise ValueError("Training and validation variable counts must match.")
        if len(x) < 2:
            raise ValueError("At least two training samples are required.")
        if not np.isfinite(self.condition_limit) or self.condition_limit < 1:
            raise ValueError("condition_limit must be finite and at least 1.")
        if not np.isfinite(self.min_improvement) or not 0 <= self.min_improvement < 1:
            raise ValueError("min_improvement must be finite and in [0, 1).")
        if self.max_terms is not None:
            PositiveIntegerInput(self.max_terms, "max_terms").validate()
        if self.bias_index is not None:
            if (
                isinstance(self.bias_index, (bool, np.bool_))
                or not isinstance(self.bias_index, (int, np.integer))
                or not 0 <= self.bias_index < x.shape[1]
            ):
                raise ValueError("bias_index must identify a feature column.")
            if not (
                np.all(x[:, self.bias_index] == 1)
                and np.all(x_val[:, self.bias_index] == 1)
            ):
                raise ValueError(
                    "The bias column must contain only ones in both datasets."
                )
        if self.feature_names is None:
            names = tuple(f"x{i}" for i in range(x.shape[1]))
        else:
            names = tuple(self.feature_names)
            if len(names) != x.shape[1] or any(
                not isinstance(name, str) or not name for name in names
            ):
                raise ValueError(
                    "feature_names must contain one nonempty name per column."
                )
            if len(set(names)) != len(names):
                raise ValueError("feature_names must be unique.")
        return x, y, x_val, y_val, names


@dataclass(frozen=True)
class LibraryValues:
    values: ArrayLike
    n_features: int | None = None

    def validate(self) -> NDArray[np.float64]:
        """Return 2D float ``values`` after checking the optional feature count."""
        x = MatrixInput(self.values, "values").validate()
        if self.n_features is not None and x.shape[1] != self.n_features:
            raise ValueError("values has the wrong number of variables.")
        return x


@dataclass(frozen=True)
class LibraryNames:
    names: list[str] | None
    n_features: int

    def validate(self) -> list[str]:
        """Return ``names`` or defaults after checking against ``n_features``."""
        names = self.names
        if names is None:
            names = [f"x{i}" for i in range(self.n_features)]
        if len(names) != self.n_features:
            raise ValueError("Provide one name for each input variable.")
        return names
