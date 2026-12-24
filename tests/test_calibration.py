from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from sdapy.dyn import SparseODE
from sdapy.dyn.calibration import _AugmentedDynamics


@pytest.fixture
def first_order():
    time = np.linspace(0, 5, 151)
    train = np.exp(time[:, None] * [-0.5, -0.9])
    return SparseODE(degree=1, window_length=15).fit(time, train)


NOISE_SETTINGS = {
    "measurement_covariance": 1e-6,
    "state_prior_covariance": 1e-5,
    "coefficient_prior_variance": 0.1,
}


def test_calibrates_multiple_outputs_without_changing_support(first_order):
    baseline = first_order.coef_.copy()
    time = np.linspace(0, 4, 101)
    rng = np.random.default_rng(42)
    truth = [-0.7, -1.25]
    signal = np.exp(time[:, None] * truth) * [1.5, 2.0]
    measured = signal + rng.normal(0.0, 1e-3, signal.shape)
    result = first_order.calibrate(
        time,
        measured,
        initial_state=signal[0],
        process_covariance_rate=np.diag([1e-8, 2e-8]),
        **NOISE_SETTINGS,
    )

    np.testing.assert_array_equal(first_order.coef_, baseline)
    np.testing.assert_array_equal(result.model.coef_ != 0, baseline != 0)
    np.testing.assert_allclose(result.model.coef_[baseline != 0], truth, atol=0.005)
    assert result.filtered_states.shape == signal.shape
    assert result.innovations.shape == signal[1:].shape
    assert np.isfinite(result.innovations).all()
    np.testing.assert_array_equal(result.coefficient_std[baseline == 0], 0)
    assert np.all(result.coefficient_std[baseline != 0] < 0.01)

    initial = [0.8, 1.1]
    test_time = np.linspace(0, 3, 73)
    expected = np.exp(test_time[:, None] * truth) * initial
    baseline_error = np.linalg.norm(first_order.simulate(test_time, initial) - expected)
    test_error = np.linalg.norm(result.model.simulate(test_time, initial) - expected)
    assert test_error < 0.05 * baseline_error


def test_calibrates_forced_second_order_using_positions_only():
    def forcing(time):
        return [np.sin(2.5 * time)]

    def reference(time, initial, coefficients):
        def rhs(at, state):
            return [state[1], coefficients @ np.r_[state, forcing(at)]]

        solution = solve_ivp(
            rhs, (time[0], time[-1]), initial, t_eval=time, rtol=1e-10, atol=1e-12
        )
        assert solution.success
        return solution.y[0]

    time = np.linspace(0, 8, 241)
    inputs = np.sin(2.5 * time)
    truth = np.array([-4, -0.4, 0.9])
    measured_train = reference(time, [1.0, 0.0], np.array([-3.5, -0.55, 0.7]))
    model = SparseODE(
        order=2, degree=1, include_bias=False, window_length=15, polyorder=4
    ).fit(time, measured_train, inputs=inputs)
    initial = [-0.5, 0.4]
    measured = reference(time, initial, truth)
    result = model.calibrate(
        time,
        measured,
        initial_state=initial[:1],
        initial_velocity=initial[1:],
        validation_inputs=inputs,
        **NOISE_SETTINGS,
    )
    np.testing.assert_allclose(result.model.coef_[:, 0], truth, atol=0.005)
    np.testing.assert_allclose(result.filtered_states[:, 0], measured, atol=0.005)

    initial = [0.7, -0.2]
    test_time = np.linspace(0, 5, 111)
    expected = reference(test_time, initial, truth)
    kwargs = {"initial_velocity": initial[1:], "inputs": forcing}
    before = model.simulate(test_time, initial[:1], **kwargs)[:, 0]
    after = result.model.simulate(test_time, initial[:1], **kwargs)[:, 0]
    assert np.linalg.norm(after - expected) < 0.05 * np.linalg.norm(before - expected)
    with pytest.raises(ValueError, match="initial_velocity"):
        model.calibrate(
            time,
            measured,
            initial_state=initial[:1],
            validation_inputs=inputs,
            **NOISE_SETTINGS,
        )
    with pytest.raises(ValueError, match="validation_inputs"):
        model.calibrate(
            time,
            measured,
            initial_state=initial[:1],
            initial_velocity=initial[1:],
            **NOISE_SETTINGS,
        )


def test_polynomial_jacobian_matches_finite_differences_at_zero(first_order):
    first_order.library_ = type(first_order.library_)(degree=2).fit([[0, 0]])
    first_order.coef_ = np.array([[1, 0], [1, 2], [3, 0], [0, 4], [2, 0], [0, 0]])
    terms, outputs = np.nonzero(first_order.coef_)
    dynamics = _AugmentedDynamics(first_order, terms, outputs)
    mean = np.r_[0.0, 2.0, first_order.coef_[terms, outputs]]
    forcing = np.empty(0)
    rate, jacobian = dynamics.evaluate(mean, forcing)
    np.testing.assert_allclose(rate[:2], first_order.predict([mean[:2]])[0])

    def derivative(delta):
        return dynamics.evaluate(mean + delta, forcing)[0]

    steps = 1e-6 * np.eye(len(mean))
    numerical = np.stack(
        [(derivative(d) - derivative(-d)) / 2e-6 for d in steps], axis=1
    )
    np.testing.assert_allclose(jacobian, numerical, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"measurement_covariance": 0}, "measurement_covariance"),
        ({"state_prior_covariance": [[1, 1], [0, 1]]}, "state_prior_covariance"),
        ({"coefficient_prior_variance": 0}, "coefficient_prior_variance"),
        ({"process_covariance_rate": -1}, "process_covariance_rate"),
        ({"validation_inputs": [1, 2]}, "validation_inputs"),
        ({"initial_state": [1]}, "initial_state"),
    ],
)
def test_rejects_invalid_calibration_inputs(first_order, overrides, message):
    settings = {"initial_state": [1, 1], **NOISE_SETTINGS, **overrides}
    with pytest.raises(ValueError, match=message):
        first_order.calibrate([0, 1], [[1, 1], [0.5, 0.5]], **settings)


def test_rejects_empty_support_and_preserves_coefficients_on_failure(
    first_order, monkeypatch
):
    baseline = first_order.coef_.copy()
    first_order.coef_[:] = 0
    kwargs = {"initial_state": [1, 1], **NOISE_SETTINGS}
    with pytest.raises(ValueError, match="active coefficient"):
        first_order.calibrate([0, 1], [[1, 1], [0.5, 0.5]], **kwargs)

    first_order.coef_[:] = baseline

    def fail(*args, **kwargs):
        return SimpleNamespace(success=False, message="integration failed")

    monkeypatch.setattr("sdapy.dyn.calibration.solve_ivp", fail)
    with pytest.raises(RuntimeError, match="sample 1: integration failed"):
        first_order.calibrate([0, 1], [[1, 1], [0.5, 0.5]], **kwargs)
    np.testing.assert_array_equal(first_order.coef_, baseline)
