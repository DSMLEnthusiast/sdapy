import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp

from sdapy.dyn import SparseODE, estimate_derivatives


def trajectory(rhs, time, initial):
    solution = solve_ivp(
        rhs, (time[0], time[-1]), initial, t_eval=time, rtol=1e-11, atol=1e-12
    )
    assert solution.success, solution.message
    return solution.y.T


def coefficients(model, column=0):
    return {
        term: value
        for term, value in zip(
            model.feature_names_, model.coef_[:, column], strict=True
        )
        if value != 0
    }


def test_smoothing_reduces_noise_and_estimates_both_derivatives():
    t = np.linspace(0, 10, 1001)
    clean = np.sin(t)
    noisy = clean + np.random.default_rng(10).normal(0, 0.01, len(t))
    result = estimate_derivatives(t, noisy, window_length=101, polyorder=5)
    interior = result.interior
    smooth, first, second = (values[:, 0] for values in result.derivatives)
    assert np.mean((smooth - clean) ** 2) < np.mean((noisy - clean) ** 2) / 5
    assert np.sqrt(np.mean((first[interior] - np.cos(t[interior])) ** 2)) < 0.02
    assert np.sqrt(np.mean((second[interior] + clean[interior]) ** 2)) < 0.15


def test_recovers_nonlinear_first_order_equation():
    t = np.linspace(0, 8, 801)
    x = trajectory(lambda t, y: [y[0] - y[0] ** 2], t, [0.1])
    model = SparseODE(order=1, degree=3, window_length=31).fit(t, x)
    discovered = coefficients(model)
    assert set(discovered) == {"x0", "x0^2"}
    assert discovered["x0"] == pytest.approx(1, rel=0.01)
    assert discovered["x0^2"] == pytest.approx(-1, rel=0.01)
    test_t = np.linspace(0, 4, 401)
    expected = trajectory(lambda t, y: [y[0] - y[0] ** 2], test_t, [0.3])
    assert_allclose(model.simulate(test_t, [0.3]), expected, atol=0.002)


def test_recovers_coupled_first_order_system():
    t = np.linspace(0, 15, 1501)

    def rhs(t, y):
        return [y[1], -2 * y[0] - 0.3 * y[1]]

    x = trajectory(rhs, t, [1.0, 0.0])
    model = SparseODE(order=1, degree=2, window_length=31, polyorder=5).fit(t, x)
    assert set(coefficients(model, 0)) == {"x1"}
    assert set(coefficients(model, 1)) == {"x0", "x1"}
    test_t = np.linspace(0, 6, 601)
    expected = trajectory(rhs, test_t, [0.2, 0.8])
    assert_allclose(model.simulate(test_t, [0.2, 0.8]), expected, atol=0.002)


def test_noisy_second_order_discovery_and_held_out_simulation():
    t = np.linspace(0, 20, 2001)

    def rhs(t, y):
        return [y[1], -4 * y[0] - 0.4 * y[1]]

    x = trajectory(rhs, t, [1.0, 0.0])[:, 0]
    noisy = x + np.random.default_rng(42).normal(0, 0.002, len(t))
    model = SparseODE(order=2, degree=3, window_length=101, polyorder=5).fit(t, noisy)
    discovered = coefficients(model)
    assert set(discovered) == {"x0", "d_x0"}
    assert discovered["x0"] == pytest.approx(-4, rel=0.03)
    assert discovered["d_x0"] == pytest.approx(-0.4, rel=0.05)
    assert "d2_x0" not in " ".join(model.feature_names_)
    test_t = np.linspace(0, 8, 801)
    expected = trajectory(rhs, test_t, [0.7, 0.3])[:, :1]
    predicted = model.simulate(test_t, [0.7], initial_velocity=[0.3])
    assert predicted.shape == expected.shape
    assert np.sqrt(np.mean((predicted - expected) ** 2)) < 0.01
    assert_allclose(model.predict([[1.0]], velocities=[[0.0]]), [[-4.0]], atol=0.12)


def test_recovers_cubic_second_order_term():
    t = np.linspace(0, 20, 2001)

    def rhs(t, y):
        return [y[1], -y[0] - 0.2 * y[1] - 0.5 * y[0] ** 3]

    x = trajectory(rhs, t, [1.5, 0.0])[:, 0]
    model = SparseODE(
        order=2, degree=3, window_length=31, polyorder=5, threshold=0.03
    ).fit(t, x)
    discovered = coefficients(model)
    assert set(discovered) == {"x0", "d_x0", "x0^3"}
    assert discovered["x0^3"] == pytest.approx(-0.5, rel=0.02)


def test_recovers_nonlinear_derivative_interaction():
    t = np.linspace(0, 30, 3001)

    def rhs(t, y):
        return [y[1], -y[0] + 0.5 * (1 - y[0] ** 2) * y[1]]

    x = trajectory(rhs, t, [0.8, 0.3])[:, 0]
    model = SparseODE(
        order=2, degree=3, window_length=31, polyorder=5, threshold=0.03
    ).fit(t, x)
    discovered = coefficients(model)
    assert set(discovered) == {"x0", "d_x0", "x0^2*d_x0"}
    assert discovered["x0"] == pytest.approx(-1, rel=0.01)
    assert discovered["d_x0"] == pytest.approx(0.5, rel=0.01)
    assert discovered["x0^2*d_x0"] == pytest.approx(-0.5, rel=0.01)


def test_known_forcing_and_prediction_requirements():
    t = np.linspace(0, 20, 2001)

    def forcing(t):
        return np.sin(1.7 * t) + 0.4 * np.cos(0.3 * t)

    def rhs(t, y):
        return [-0.7 * y[0] + 1.4 * forcing(t)]

    x = trajectory(rhs, t, [0.3])
    model = SparseODE(degree=2, window_length=31, polyorder=5).fit(
        t, x, inputs=forcing(t)
    )
    discovered = coefficients(model)
    assert set(discovered) == {"x0", "u0"}
    assert discovered["x0"] == pytest.approx(-0.7, rel=0.01)
    assert discovered["u0"] == pytest.approx(1.4, rel=0.01)
    assert_allclose(
        model.simulate(t, [0.3], inputs=lambda at: [forcing(at)]), x, atol=0.003
    )
    with pytest.raises(ValueError, match="inputs are required"):
        model.predict(x)
    with pytest.raises(ValueError, match="callable"):
        model.simulate(t, [0.3])


@pytest.mark.parametrize(
    ("time", "signals", "kwargs", "message"),
    [
        ([0, 1, 1, 2], [1, 2, 3, 4], {}, "strictly increasing"),
        ([0, 1, 2, 4], [1, 2, 3, 4], {}, "uniformly"),
        (np.arange(30), np.ones(29), {}, "same number"),
        (np.arange(30), [np.nan] * 30, {}, "finite"),
        (np.arange(30), np.ones(30), {"window_length": 10}, "odd"),
        (np.arange(30), np.ones(30), {"polyorder": 1}, "polyorder"),
        (np.arange(10), np.ones(10), {}, "more samples"),
        (np.arange(30), np.ones(30), {"order": 3}, "1 or 2"),
        (np.arange(30), np.ones(30), {"order": True}, "integer"),
    ],
)
def test_invalid_measurements_and_derivative_options(time, signals, kwargs, message):
    with pytest.raises(ValueError, match=message):
        estimate_derivatives(time, signals, **kwargs)


def test_prediction_state_and_velocity_validation():
    model = SparseODE(order=2, degree=1).fit(
        np.linspace(0, 10, 1001), np.sin(np.linspace(0, 10, 1001))
    )
    with pytest.raises(ValueError, match="velocities are required"):
        model.predict([1.0])
    with pytest.raises(ValueError, match="same shape"):
        model.predict([[1.0]], velocities=[[1.0, 2.0]])
    with pytest.raises(ValueError, match="initial_velocity"):
        model.simulate([0, 1], [1.0])
    with pytest.raises(ValueError, match="initial_state"):
        model.simulate([0, 1], [np.nan], initial_velocity=[0.0])


def test_use_before_fit_is_explicit_error():
    model = SparseODE()
    with pytest.raises(RuntimeError, match="Fit"):
        model.predict([1.0])
    with pytest.raises(RuntimeError, match="Fit"):
        model.simulate([0, 1], [1.0])
