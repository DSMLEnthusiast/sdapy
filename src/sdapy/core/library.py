"""Polynomial candidate terms, including cross-variable interactions."""

from collections import Counter
from itertools import combinations_with_replacement

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import LibraryNames, LibraryValues, PositiveIntegerInput


class PolynomialLibrary:
    """Enumerate all monomials up to a finite total degree.

    For two variables and degree two: 1, x0, x1, x0^2, x0*x1, x1^2.
    """

    def __init__(self, degree: int = 3, *, include_bias: bool = True):
        """Set maximum ``degree`` and ``include_bias``; return None."""
        PositiveIntegerInput(degree, "degree").validate()
        self.degree = degree
        self.include_bias = include_bias

    def fit(self, values: ArrayLike) -> "PolynomialLibrary":
        """Enumerate terms for columns of ``values`` and return the fitted library."""
        x = LibraryValues(values).validate()
        self.n_features_in_ = x.shape[1]
        self.terms_ = tuple(
            term
            for degree in range(0 if self.include_bias else 1, self.degree + 1)
            for term in combinations_with_replacement(range(x.shape[1]), degree)
        )
        return self

    def _check_fitted(self) -> None:
        """Check this library's fitted state; return None or raise RuntimeError."""
        if not hasattr(self, "terms_"):
            raise RuntimeError("Fit the polynomial library first.")

    def transform(self, values: ArrayLike) -> NDArray[np.float64]:
        """Return the fitted polynomial terms for each sample in ``values``."""
        self._check_fitted()
        x = LibraryValues(values, self.n_features_in_).validate()
        with np.errstate(over="raise", invalid="raise"):
            result = np.column_stack(
                [np.prod(x[:, term], axis=1) for term in self.terms_]
            )
        if not np.isfinite(result).all():
            raise ValueError("Polynomial features produced nonfinite values.")
        return result

    def fit_transform(self, values: ArrayLike) -> NDArray[np.float64]:
        """Fit using ``values`` and return its polynomial feature matrix."""
        return self.fit(values).transform(values)

    def get_feature_names(self, names: list[str] | None = None) -> tuple[str, ...]:
        """Return term names using ``names`` for input variables, or default names."""
        self._check_fitted()
        names = LibraryNames(names, self.n_features_in_).validate()
        return tuple(
            "*".join(
                names[index] if power == 1 else f"{names[index]}^{power}"
                for index, power in Counter(term).items()
            )
            or "1"
            for term in self.terms_
        )
