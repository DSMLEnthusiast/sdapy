import numpy as np
import pytest
from numpy.testing import assert_allclose

from sdapy.dyn import PolynomialLibrary, sequential_threshold_least_squares


def test_library_enumerates_derivative_interactions_without_duplicates():
    values = np.array([[2, 3], [4, 5]], dtype=float)
    library = PolynomialLibrary(3)
    terms = library.fit_transform(values)
    assert library.get_feature_names(["x", "d_x"]) == (
        "1",
        "x",
        "d_x",
        "x^2",
        "x*d_x",
        "d_x^2",
        "x^3",
        "x^2*d_x",
        "x*d_x^2",
        "d_x^3",
    )
    assert_allclose(terms[0], [1, 2, 3, 4, 6, 9, 8, 12, 18, 27])
    no_bias = PolynomialLibrary(2, include_bias=False).fit_transform(values)
    assert_allclose(no_bias, terms[:, 1:6])


def test_sparse_support_and_coefficients_are_invariant_to_units():
    rng = np.random.default_rng(7)
    features = np.column_stack((rng.normal(size=(500, 4)), np.zeros(500)))
    target = 2 * features[:, 0] - 0.8 * features[:, 2]
    coef = sequential_threshold_least_squares(features, target)
    assert_allclose(coef[:, 0], [2, 0, -0.8, 0, 0], atol=1e-12)
    scales = np.array([1e-4, 1e4, 1e2, 0.1, 1])
    scaled = sequential_threshold_least_squares(features * scales, target * 100)
    assert_allclose(scaled[:, 0] * scales / 100, coef[:, 0], atol=1e-12)


def test_multiple_targets_zero_target_and_all_pruned_warning():
    x = np.arange(1, 21, dtype=float)[:, None]
    targets = np.column_stack((2 * x[:, 0], np.zeros(20)))
    assert_allclose(
        sequential_threshold_least_squares(x, targets), [[2, 0]], atol=1e-12
    )
    with pytest.warns(RuntimeWarning, match="all candidate terms"):
        result = sequential_threshold_least_squares(x, x, threshold=2)
    assert_allclose(result, 0)


def test_rms_normalization_does_not_overflow_large_finite_measurements():
    x = np.linspace(1, 2, 100)[:, None] * 1e200
    coef = sequential_threshold_least_squares(x, 2 * x)
    assert_allclose(coef, [[2]], atol=1e-12)


@pytest.mark.parametrize(
    "kwargs", [{"threshold": -1}, {"alpha": np.nan}, {"max_iter": 0}]
)
def test_invalid_regression_parameters(kwargs):
    with pytest.raises(ValueError):
        sequential_threshold_least_squares(np.ones((10, 1)), np.ones(10), **kwargs)


def test_underdetermined_library_is_rejected():
    with pytest.raises(ValueError, match="as many samples"):
        sequential_threshold_least_squares(np.ones((3, 4)), np.ones(3))


def test_dependent_retained_terms_warn_without_changing_the_fit():
    x = np.random.default_rng(3).normal(size=100)
    with pytest.warns(RuntimeWarning, match="linearly dependent"):
        coef = sequential_threshold_least_squares(np.column_stack((x, x)), 2 * x)
    assert_allclose(coef[:, 0], [1, 1], atol=1e-12)
