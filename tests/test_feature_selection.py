import numpy as np
import pytest
from numpy.testing import assert_allclose

from sdapy.dyn import SparseODE, forward_select


def test_forward_select_continues_from_prefix_with_excluded_feature():
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(2, 400))
    duplicate = b + 0.01 * rng.normal(size=len(b))
    x = np.column_stack((a, b, duplicate))
    y = 2 * a + b
    names = ("a", "b", "duplicate")
    first = (
        forward_select(x[:200], y[:200], x[200:], y[200:], feature_names=names)
        .histories[0]
        .selected_features
    )
    assert first[0] == "a"
    assert len(first) == 2
    continued = forward_select(
        x[:200],
        y[:200],
        x[200:],
        y[200:],
        feature_names=names,
        initial_features=first[:-1],
        excluded_features=first[-1:],
    )
    second = continued.histories[0].selected_features
    assert second[0] == "a"
    assert len(second) == 2
    assert second[-1] != first[-1]
    with pytest.raises(ValueError, match="disjoint"):
        forward_select(
            x,
            y,
            x,
            y,
            feature_names=names,
            initial_features=("a",),
            excluded_features=("a",),
        )


def test_forward_select_reports_collinearity_and_original_unit_coefficients():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(500, 2))
    duplicate = x[:, 0] + 0.02 * rng.normal(size=len(x))
    design = np.column_stack((np.ones(len(x)), x[:, 0], duplicate, x[:, 1]))
    target = 3 + 2 * x[:, 0] - 0.7 * x[:, 1]
    result = forward_select(
        design[:250],
        target[:250],
        design[250:],
        target[250:],
        feature_names=["1", "x", "near_x", "y"],
        bias_index=0,
    )
    assert_allclose(design[250:] @ result.coefficients[:, 0], target[250:], atol=0.15)
    history = result.histories[0]
    assert len(history.selected_features) == 2
    assert "y" in history.selected_features
    assert len(set(history.selected_features) & {"x", "near_x"}) == 1
    assert len(history.condition_history) == 2
    assert history.condition_history[0] == pytest.approx(1)
    trials = [trial for round_ in history.rounds for trial in round_.trials]
    rejected = [trial for trial in trials if {"x", "near_x"} <= set(trial.feature_set)]
    assert rejected[0].rejection_reason == "condition_limit"
    assert rejected[0].condition_number > 50
    assert history.stop_reason == "no_admissible_candidates"


def test_condition_is_squared_design_condition_and_scale_invariant():
    rng = np.random.default_rng(11)
    a = rng.normal(size=300)
    b = 0.7 * a + rng.normal(size=300)
    c = np.ones(300)
    original = np.column_stack((c, a, b))
    target = 2 * a + b
    kwargs = dict(
        bias_index=0,
        condition_limit=100,
        min_improvement=0,
        feature_names=["1", "a", "b"],
    )
    result = forward_select(
        original[:150], target[:150], original[150:], target[150:], **kwargs
    )
    scaled = original * np.array([1, 1e-6, 1e5])
    changed = forward_select(
        scaled[:150], target[:150], scaled[150:], target[150:], **kwargs
    )
    history = result.histories[0]
    assert history.selected_features == changed.histories[0].selected_features
    assert_allclose(history.condition_history, changed.histories[0].condition_history)
    assert_allclose(
        changed.coefficients[:, 0] * [1, 1e-6, 1e5],
        result.coefficients[:, 0],
        atol=1e-14,
    )
    correlation = np.corrcoef(original[:150, 1:].T)
    assert history.condition_history[-1] == pytest.approx(np.linalg.cond(correlation))


def test_rank_deficiency_and_zero_columns_are_recorded():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 300))
    x = np.column_stack((a, b, a + b, np.zeros(len(a))))
    y = a + 2 * b
    result = forward_select(
        x[:150], y[:150], x[150:], y[150:], condition_limit=1e8, min_improvement=0
    )
    trials = [t for round_ in result.histories[0].rounds for t in round_.trials]
    assert any(t.rejection_reason == "zero_or_negligible_scale" for t in trials)
    assert any(t.rejection_reason == "rank_deficient" for t in trials)
    assert_allclose(x[150:] @ result.coefficients[:, 0], y[150:], atol=1e-12)


def test_multiple_targets_intercept_free_and_max_terms():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(400, 2)) + [2, 5]
    y = np.column_stack((2 * x[:, 0] - 3 * x[:, 1], 4 * x[:, 1]))
    result = forward_select(
        x[:200], y[:200], x[200:], y[200:], min_improvement=0, max_terms=1
    )
    assert result.coefficients.shape == (2, 2)
    assert all(len(history.selected_features) == 1 for history in result.histories)
    assert all(history.stop_reason == "max_terms" for history in result.histories)
    assert result.coefficients[1, 1] == pytest.approx(4)
    assert result.coefficients[0, 1] == 0


def test_validation_scoring_and_no_improvement():
    x = np.linspace(-1, 1, 100)[:, None]
    result = forward_select(x, x[:, 0], x, -x[:, 0], min_improvement=0)
    history = result.histories[0]
    assert history.selected_features == ()
    assert history.stop_reason == "no_sufficient_improvement"
    assert history.rounds[0].trials[0].relative_improvement < 0
    assert_allclose(result.coefficients, 0)
    zero = forward_select(x, np.zeros(100), x, np.zeros(100))
    assert zero.histories[0].stop_reason == "no_sufficient_improvement"


def test_minimum_improvement_and_candidate_history():
    rng = np.random.default_rng(16)
    orthogonal, _ = np.linalg.qr(rng.normal(size=(200, 3)))
    x = orthogonal[:, :2]
    target = x[:, 0] + 0.1 * x[:, 1] + orthogonal[:, 2]
    strict = forward_select(x, target, x, target, min_improvement=0.05)
    relaxed = forward_select(x, target, x, target, min_improvement=0)
    assert strict.histories[0].selected_features == ("x0",)
    last_trial = strict.histories[0].rounds[-1].trials[0]
    assert last_trial.rejection_reason == "insufficient_improvement"
    assert 0 < last_trial.relative_improvement < 0.05
    assert relaxed.histories[0].selected_features == ("x0", "x1")


def test_no_intercept_uses_uncentered_gram_matrix():
    rng = np.random.default_rng(18)
    x = rng.normal(size=(200, 2)) + [5, -4]
    target = 2 * x[:, 0] + 3 * x[:, 1]
    result = forward_select(
        x, target, x, target, condition_limit=100, min_improvement=0
    )
    rms = np.sqrt(np.mean(x**2, axis=0))
    normalized = x / rms
    assert result.histories[0].condition_history[-1] == pytest.approx(
        np.linalg.cond(normalized.T @ normalized)
    )
    assert_allclose(result.coefficients[:, 0], [2, 3], atol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"condition_limit": 0.9},
        {"condition_limit": np.inf},
        {"min_improvement": 1},
        {"min_improvement": -0.1},
        {"max_terms": 0},
        {"bias_index": 0},
        {"feature_names": ["a", "a"]},
    ],
)
def test_invalid_selector_inputs(kwargs):
    x = np.column_stack((np.arange(10), np.arange(10) ** 2))
    with pytest.raises(ValueError):
        forward_select(x, x[:, 0], x, x[:, 0], **kwargs)


def test_forward_ode_on_independent_exponential_trajectories():
    t = np.linspace(0, 5, 501)
    train = 2 * np.exp(-0.7 * t)
    validation = 1.3 * np.exp(-0.7 * t)
    model = SparseODE(
        selection="forward", degree=2, window_length=31, min_improvement=0.05
    ).fit(t, train, validation_data=(t, validation))
    assert model.selection_history_[0].selected_features == ("x0",)
    assert model.coef_[model.feature_names_.index("x0"), 0] == pytest.approx(
        -0.7, rel=0.01
    )
    test_time = np.linspace(0, 3, 301)
    assert_allclose(
        model.simulate(test_time, [0.8])[:, 0],
        0.8 * np.exp(-0.7 * test_time),
        atol=0.002,
    )


def test_forward_second_order_ode_and_forcing_validation():
    from scipy.integrate import solve_ivp

    t = np.linspace(0, 15, 1501)

    def rhs(at, state):
        return [state[1], -4 * state[0] - 0.4 * state[1] + np.sin(at)]

    def sample(initial):
        solution = solve_ivp(
            rhs, (t[0], t[-1]), initial, t_eval=t, rtol=1e-10, atol=1e-12
        )
        assert solution.success
        return solution.y[0]

    train, validation = sample([1, 0]), sample([0.6, 0.2])
    model = SparseODE(
        selection="forward", order=2, degree=1, window_length=31, polyorder=5
    ).fit(
        t,
        train,
        inputs=np.sin(t),
        validation_data=(t, validation),
        validation_inputs=np.sin(t),
    )
    assert set(model.selection_history_[0].selected_features) == {"x0", "d_x0", "u0"}
    expected = {"x0": -4, "d_x0": -0.4, "u0": 1}
    for name, coefficient in expected.items():
        assert model.coef_[model.feature_names_.index(name), 0] == pytest.approx(
            coefficient, rel=0.01
        )
    with pytest.raises(ValueError, match="validation_inputs"):
        SparseODE(selection="forward").fit(
            t, train, inputs=np.sin(t), validation_data=(t, validation)
        )


def test_forward_model_validation_requirements_and_default_compatibility():
    t = np.linspace(0, 5, 501)
    x = np.exp(-t)
    with pytest.raises(ValueError, match="requires validation_data"):
        SparseODE(selection="forward").fit(t, x)
    with pytest.raises(ValueError, match="only used for forward"):
        SparseODE().fit(t, x, validation_data=(t, x))
    with pytest.raises(ValueError, match="state counts"):
        SparseODE(selection="forward").fit(
            t, x, validation_data=(t, np.column_stack((x, x)))
        )
    assert SparseODE().fit(t, x).selection_history_ is None


def test_constant_columns_are_unusable_when_fitting_an_intercept():
    rng = np.random.default_rng(5)
    constants = rng.uniform(-1000, 1000, 300)
    signal = rng.normal(size=999)
    x = np.column_stack((np.ones(999), np.tile(constants, (999, 1)), signal))
    x_val = x.copy()
    x_val[:, 1:-1] += 1
    result = forward_select(x, signal, x_val, signal + 1, bias_index=0, max_terms=1)
    trials = result.histories[0].rounds[0].trials
    assert {trial.rejection_reason for trial in trials[:-1]} == {
        "zero_or_negligible_scale"
    }
