from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from sdapy.dyn import SparseODE
from sdapy.dyn.calibration import _AugmentedDynamics, _covariance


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
        ({"rtol": 0}, "rtol"),
        ({"max_step": np.nan}, "max_step"),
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


def test_calibration_is_independent_of_signal_units():
    rate = np.array([-36.0, -0.3])

    def simulate(time, initial, coefficients):
        return solve_ivp(
            lambda _, s: [s[1], coefficients @ s],
            (time[0], time[-1]),
            initial,
            t_eval=time,
            rtol=1e-11,
            atol=1e-13,
        ).y[0]

    train_time = np.linspace(0, 8, 1601)
    train = simulate(train_time, [1.0, 0.0], np.array([-35.5, -0.35]))
    time = np.arange(30) * 0.7
    measured = simulate(time, [0.8, 0.0], rate)

    def calibrate(scale):
        model = SparseODE(
            order=2, degree=1, include_bias=False, window_length=21, polyorder=5
        ).fit(train_time, scale * train)
        assert np.count_nonzero(model.coef_) == 2
        return model.calibrate(
            time,
            scale * measured,
            initial_state=[0.8 * scale],
            initial_velocity=[0.0],
            measurement_covariance=1e-6 * scale**2,
            state_prior_covariance=1e-6 * scale**2,
            coefficient_prior_variance=0.1,
        )

    expected = calibrate(1.0)
    np.testing.assert_allclose(expected.model.coef_[:, 0], rate, atol=0.01)
    for scale in (1e-6, 1e6):
        result = calibrate(scale)
        np.testing.assert_allclose(result.model.coef_, expected.model.coef_, rtol=1e-5)
        np.testing.assert_allclose(
            result.coefficient_std, expected.coefficient_std, rtol=1e-3
        )


def test_accepts_singular_process_covariance_with_rounding_error():
    matrices = [
        0.3 * np.outer(g, g) for g in ([dt**2 / 2, dt] for dt in np.arange(1, 51) / 50)
    ]
    assert min(np.linalg.eigvalsh(m)[0] for m in matrices) < 0
    for matrix in matrices:
        _covariance(matrix, 2, "process", allow_zero=True)
    for invalid in ([[1, 0], [0, -1e-6]], [[1, 0], [0, -1e-20]], [[1, 2], [2, 1]]):
        with pytest.raises(ValueError, match="semidefinite"):
            _covariance(invalid, 2, "process", allow_zero=True)


@pytest.mark.parametrize("method", ["RK45", "LSODA"])
def test_nonlinear_irregular_calibration_matches_reference_filter(method):
    """Compare with a hand-derived EKF for x' = a*x + b*x**2."""
    train_time = np.linspace(0, 6, 601)
    train = 1 / (1 + 9 * np.exp(-train_time))
    model = SparseODE(degree=2, include_bias=False).fit(train_time, train)
    assert np.all(model.coef_ != 0)

    rng = np.random.default_rng(11)
    time = np.r_[0, np.cumsum(rng.uniform(0.05, 0.4, 25))]
    observed = 1 / (1 + 4 * np.exp(-1.2 * time)) + rng.normal(0, 1e-3, len(time))
    measurement, process = 1e-5, 2e-6
    mean = np.r_[0.2, model.coef_[:, 0]]
    covariance = np.diag([1e-4, 0.1, 0.1])

    def rates(m, p):
        x, a, b = m
        jacobian = np.zeros((3, 3))
        jacobian[0] = [a + 2 * b * x, x, x**2]
        return (
            np.array([a * x + b * x**2, 0, 0]),
            jacobian @ p + p @ jacobian.T + np.diag([process, 0, 0]),
        )

    for step, value in zip(np.diff(time), observed[1:], strict=True):
        h = step / 50
        for _ in range(50):
            k1 = rates(mean, covariance)
            k2 = rates(mean + h / 2 * k1[0], covariance + h / 2 * k1[1])
            k3 = rates(mean + h / 2 * k2[0], covariance + h / 2 * k2[1])
            k4 = rates(mean + h * k3[0], covariance + h * k3[1])
            mean = mean + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            covariance = covariance + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        gain = covariance[:, 0] / (covariance[0, 0] + measurement)
        mean = mean + gain * (value - mean[0])
        covariance = covariance - np.outer(gain, covariance[0])

    result = model.calibrate(
        time,
        observed,
        initial_state=[0.2],
        measurement_covariance=measurement,
        state_prior_covariance=1e-4,
        coefficient_prior_variance=0.1,
        process_covariance_rate=process,
        method=method,
    )
    np.testing.assert_allclose(result.filtered_states[-1, 0], mean[0], rtol=1e-5)
    np.testing.assert_allclose(result.model.coef_[:, 0], mean[1:], rtol=1e-5)
    np.testing.assert_allclose(
        result.coefficient_std[:, 0], np.sqrt(np.diag(covariance)[1:]), rtol=1e-4
    )
