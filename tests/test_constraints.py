import numpy as np
import pytest
import sympy as sp
from numpy.testing import assert_allclose

from sdapy.constraints import discover_constraints, find_constraints
from sdapy.core import PolynomialLibrary, forward_select
from sdapy.dyn import forward_select as ode_forward_select
from sdapy.dyn.feature_selection import forward_select as legacy_forward_select


def test_mass_balance_with_independent_validation_and_condition_diagnostics():
    rng = np.random.default_rng(42)
    flows = rng.uniform(1, 10, size=(400, 3))
    outflow = flows[:, 0] + flows[:, 1] - flows[:, 2]
    result = find_constraints(
        flows[:200],
        outflow[:200],
        validation_features=flows[200:],
        validation_targets=outflow[200:],
        feature_names=["in1", "in2", "out1"],
        target_names=["out2"],
        min_improvement=0,
    )
    assert result.feature_names == ("in1", "in2", "out1")
    assert result.target_names == ("out2",)
    assert_allclose(result.coefficients[:, 0], [1, 1, -1], atol=1e-12)
    assert_allclose(flows[200:] @ result.coefficients[:, 0], outflow[200:], atol=1e-12)
    assert len(result.selection.histories[0].condition_history) == 3
    assert forward_select is ode_forward_select is legacy_forward_select


def test_distinct_libraries_and_explicit_intercept():
    rng = np.random.default_rng(31)
    x = rng.normal(size=(400, 2))
    y = 4 + 2 * x[:, 0] - 3 * x[:, 1]
    result = find_constraints(
        x[:200],
        y[:200],
        validation_features=x[200:],
        validation_targets=y[200:],
        feature_library=PolynomialLibrary(degree=2, include_bias=True),
        target_library=PolynomialLibrary(degree=1, include_bias=False),
        feature_names=["pressure", "flow"],
        target_names=["balance"],
        bias_index=0,
        min_improvement=0,
    )
    assert result.feature_names == (
        "1",
        "pressure",
        "flow",
        "pressure^2",
        "pressure*flow",
        "flow^2",
    )
    assert_allclose(result.coefficients[:, 0], [4, 2, -3, 0, 0, 0], atol=1e-12)


def test_target_library_can_transform_observed_y():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(400, 1))
    result = find_constraints(
        x[:200],
        x[:200],
        validation_features=x[200:],
        validation_targets=x[200:],
        feature_library=PolynomialLibrary(degree=2, include_bias=False),
        target_library=PolynomialLibrary(degree=2, include_bias=False),
        min_improvement=0,
    )
    assert result.target_names == ("y0", "y0^2")
    assert_allclose(result.coefficients, np.eye(2), atol=1e-12)


def test_validation_prevents_an_in_sample_only_relation():
    x = np.arange(1, 11)
    result = find_constraints(
        x, x, validation_features=x, validation_targets=-x, min_improvement=0
    )
    assert result.selection.histories[0].selected_features == ()
    assert result.selection.histories[0].stop_reason == "no_sufficient_improvement"


def test_constraint_selection_rejects_collinear_candidate():
    rng = np.random.default_rng(42)
    variables = rng.normal(size=(500, 2))
    duplicate = variables[:, 0] + 0.02 * rng.normal(size=len(variables))
    features = np.column_stack((variables[:, 0], duplicate, variables[:, 1]))
    target = 2 * variables[:, 0] - 0.7 * variables[:, 1]
    result = find_constraints(
        features[:250],
        target[:250],
        validation_features=features[250:],
        validation_targets=target[250:],
        feature_names=["x", "near_x", "z"],
        condition_limit=50,
    )
    trials = [
        trial
        for round_ in result.selection.histories[0].rounds
        for trial in round_.trials
    ]
    rejected = [trial for trial in trials if {"x", "near_x"} <= set(trial.feature_set)]
    assert rejected[0].rejection_reason == "condition_limit"
    assert rejected[0].condition_number > 50
    assert_allclose(features[250:] @ result.coefficients[:, 0], target[250:], atol=0.15)


def test_libraries_fit_only_training_data_and_transform_validation_data():
    class TrackingLibrary:
        def __init__(self):
            self.fit_sizes = []
            self.transform_sizes = []

        def fit(self, values):
            self.fit_sizes.append(len(values))
            return self

        def transform(self, values):
            self.transform_sizes.append(len(values))
            return values

        def get_feature_names(self, names=None):
            return tuple(names)

    x = np.arange(1, 21)
    feature_library = TrackingLibrary()
    target_library = TrackingLibrary()
    find_constraints(
        x[:12],
        x[:12],
        validation_features=x[12:],
        validation_targets=x[12:],
        feature_library=feature_library,
        target_library=target_library,
    )
    for library in (feature_library, target_library):
        assert library.fit_sizes == [12]
        assert library.transform_sizes == [12, 8]


def test_rejects_mismatched_data_or_reused_library():
    x = np.arange(10)
    library = PolynomialLibrary()
    with pytest.raises(ValueError, match="separate"):
        find_constraints(
            x,
            x,
            validation_features=x,
            validation_targets=x,
            feature_library=library,
            target_library=library,
        )
    with pytest.raises(ValueError, match="variable counts"):
        find_constraints(
            x,
            x,
            validation_features=np.column_stack((x, x)),
            validation_targets=x,
        )
    with pytest.raises(ValueError, match="unique"):
        find_constraints(
            np.column_stack((x, x)),
            x,
            validation_features=np.column_stack((x, x)),
            validation_targets=x,
            feature_names=["x", "x"],
        )


def test_discovers_independent_constraints_with_other_targets_as_predictors():
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(2, 400))
    x = np.column_stack((a, b))
    y = np.column_stack((a + b, a - b))
    result = discover_constraints(
        x[:200],
        y[:200],
        validation_features=x[200:],
        validation_targets=y[200:],
        feature_names=["a", "b"],
        target_names=["c", "d"],
        min_validation_r2=0.999,
        max_validation_rmse=[1e-10, 1e-10],
        min_improvement=0,
    )
    assert len(result.constraints) == 2
    assert any(
        constraint.target_coefficients[1] != 0 for constraint in result.constraints
    )
    assert any(attempt.status == "dependent" for attempt in result.attempts)
    for constraint in result.constraints:
        residual = (
            x[200:] @ constraint.feature_coefficients
            + y[200:] @ constraint.target_coefficients
        )
        assert_allclose(residual, 0, atol=1e-10)
        assert constraint.validation_r2 >= 0.999
        assert constraint.simplified_expression is not None
    assert any(
        attempt.history.selected_features == ("a", "d") for attempt in result.attempts
    )


def test_equivalent_relations_with_different_target_units_are_deduplicated():
    rng = np.random.default_rng(8)
    x = rng.normal(size=300)
    signal = rng.normal(size=300)
    y = np.column_stack((1000 * signal, signal))
    result = discover_constraints(
        x[:150],
        y[:150],
        validation_features=x[150:],
        validation_targets=y[150:],
        min_validation_r2=0.999,
        max_validation_rmse=[1e-8, 1e-10],
    )
    assert len(result.constraints) == 1
    assert any(attempt.status == "dependent" for attempt in result.attempts)


def test_simplified_duplicate_is_not_reported_as_an_independent_expression():
    rng = np.random.default_rng(7)
    x = rng.normal(size=400)
    y = rng.normal(size=400)
    targets = np.column_stack((y, y + 0.001 * rng.normal(size=len(y))))
    result = discover_constraints(
        x[:200],
        targets[:200],
        validation_features=x[200:],
        validation_targets=targets[200:],
        min_validation_r2=0.99,
        max_validation_rmse=0.01,
        independence_tolerance=1e-10,
    )
    assert len(result.constraints) == 2
    assert result.constraints[0].simplification_status == "accepted"
    assert result.constraints[1].simplification_status == "dependent"
    assert result.constraints[1].simplified_expression is None


def test_search_continues_to_an_independent_relation_for_same_target():
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(2, 400))
    x = np.column_stack((a, b, a - b))
    y = a + b
    result = discover_constraints(
        x[:200],
        y[:200],
        validation_features=x[200:],
        validation_targets=y[200:],
        feature_names=["a", "b", "c"],
        target_names=["d"],
        min_validation_r2=0.999,
        max_validation_rmse=1e-10,
        min_improvement=0,
    )
    assert len(result.constraints) == 2
    assert all(constraint.target == "d" for constraint in result.constraints)
    assert result.attempts[0].history.selected_features[-1] not in (
        result.attempts[1].history.selected_features
    )
    for constraint in result.constraints:
        assert_allclose(
            x[200:] @ constraint.feature_coefficients
            + y[200:] * constraint.target_coefficients[0],
            0,
            atol=1e-10,
        )


def test_polynomial_library_produces_symbolic_monomials():
    rng = np.random.default_rng(3)
    x = rng.uniform(-2, 2, 400)
    y = x**2
    result = discover_constraints(
        x[:200],
        y[:200],
        validation_features=x[200:],
        validation_targets=y[200:],
        feature_library=PolynomialLibrary(degree=2, include_bias=False),
        feature_names=["x"],
        target_names=["y"],
        min_validation_r2=0.999,
        max_validation_rmse=1e-10,
        min_improvement=0,
    )
    assert result.constraints[0].simplified_expression == sp.Eq(
        sp.Symbol("y"), sp.Symbol("x") ** 2, evaluate=False
    )


def test_search_refits_and_renders_explicit_bias():
    x = np.linspace(-2, 2, 200)
    y = 3 + 2 * x
    result = discover_constraints(
        x[:100],
        y[:100],
        validation_features=x[100:],
        validation_targets=y[100:],
        feature_library=PolynomialLibrary(degree=1, include_bias=True),
        feature_names=["x"],
        target_names=["y"],
        bias_index=0,
        min_validation_r2=0.999,
        max_validation_rmse=1e-10,
    )
    assert_allclose(result.constraints[0].feature_coefficients, [3, 2], atol=1e-12)
    assert result.constraints[0].simplified_expression == sp.Eq(
        sp.Symbol("y"), 3 + 2 * sp.Symbol("x"), evaluate=False
    )


def test_symbolic_rationalization_is_verified_on_validation_data():
    x = np.linspace(-2, 2, 200)
    kwargs = dict(
        validation_features=x[100:],
        min_validation_r2=0.999,
        max_validation_rmse=1e-10,
        feature_names=["x"],
        target_names=["y"],
    )
    rational = discover_constraints(
        x[:100],
        2 * x[:100] / 3,
        validation_targets=2 * x[100:] / 3,
        max_denominator=10,
        **kwargs,
    ).constraints[0]
    assert rational.simplified_expression == sp.Eq(
        sp.Symbol("y"), sp.Rational(2, 3) * sp.Symbol("x"), evaluate=False
    )
    assert rational.simplification_status == "accepted"
    irrational = discover_constraints(
        x[:100],
        np.pi * x[:100],
        validation_targets=np.pi * x[100:],
        max_denominator=2,
        **kwargs,
    ).constraints[0]
    assert irrational.simplified_expression is None
    assert irrational.simplification_status == "validation_failed"
    assert irrational.simplified_validation_rmse > 1e-10


def test_rejects_invalid_validation_and_constant_target_r2():
    x = np.arange(20, dtype=float)
    with pytest.raises(ValueError, match="max_validation_rmse"):
        discover_constraints(
            x[:10],
            x[:10],
            validation_features=x[10:],
            validation_targets=x[10:],
            min_validation_r2=0.9,
            max_validation_rmse=-1,
        )
    result = discover_constraints(
        x[:10],
        np.full(10, 0.1),
        validation_features=x[10:],
        validation_targets=np.full(10, 0.1),
        min_validation_r2=0.9,
        max_validation_rmse=1,
    )
    assert not result.constraints
    assert result.attempts[-1].status == "undefined_r2"


@pytest.mark.parametrize(
    ("validation_factor", "validation_offset", "min_r2", "max_rmse"),
    [(1, 0.1, 0.9, 0.05), (2, 0, 0.9, 2)],
)
def test_both_r2_and_rmse_are_required(
    validation_factor, validation_offset, min_r2, max_rmse
):
    x = np.linspace(-2, 2, 100)
    result = discover_constraints(
        x,
        x,
        validation_features=x,
        validation_targets=validation_factor * x + validation_offset,
        min_validation_r2=min_r2,
        max_validation_rmse=max_rmse,
    )
    assert not result.constraints
    attempt = result.attempts[0]
    assert attempt.status == "validation_failed"
    if validation_offset:
        assert attempt.validation_r2 >= min_r2
        assert attempt.validation_rmse > max_rmse
    else:
        assert attempt.validation_r2 < min_r2
        assert attempt.validation_rmse <= max_rmse


@pytest.mark.parametrize("offset", [0.0, 21.0, -300.0, 1e5])
def test_search_with_bias_is_independent_of_target_offset(offset):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(400, 2))
    y = offset + x[:, 0]
    result = discover_constraints(
        x[:200],
        y[:200],
        validation_features=x[200:],
        validation_targets=y[200:],
        feature_library=PolynomialLibrary(degree=1, include_bias=True),
        bias_index=0,
        min_validation_r2=0.999,
        max_validation_rmse=1e-8,
    )
    assert len(result.constraints) == 1
    coefficients = result.constraints[0].feature_coefficients
    assert_allclose(coefficients, [offset, 1, 0], atol=1e-9)
    if offset == 0:
        assert coefficients[0] == 0
