"""Discover x'' = -4*x - 0.4*x' from noisy displacement measurements."""

import numpy as np
from scipy.integrate import solve_ivp

from sdapy.dyn import SparseODE


def oscillator(time, state):
    """Return position and velocity derivatives for ``state`` at ``time``."""
    return [state[1], -4 * state[0] - 0.4 * state[1]]


def main():
    """Generate and print a discovered oscillator model; return None."""
    time = np.linspace(0, 20, 2001)
    truth = solve_ivp(
        oscillator,
        (time[0], time[-1]),
        [1.0, 0.0],
        t_eval=time,
        rtol=1e-10,
        atol=1e-12,
    )
    if not truth.success:
        raise RuntimeError(truth.message)
    noisy = truth.y[0] + np.random.default_rng(42).normal(0, 0.002, len(time))
    model = SparseODE(
        order=2, degree=3, window_length=101, polyorder=5, threshold=0.05
    ).fit(time, noisy)
    print("Discovered:", *model.equations(), sep="\n")

    test_time = np.linspace(0, 8, 801)
    held_out = solve_ivp(
        oscillator,
        (0, 8),
        [0.7, 0.3],
        t_eval=test_time,
        rtol=1e-10,
        atol=1e-12,
    )
    if not held_out.success:
        raise RuntimeError(held_out.message)
    predicted = model.simulate(test_time, initial_state=[0.7], initial_velocity=[0.3])
    rmse = np.sqrt(np.mean((predicted[:, 0] - held_out.y[0]) ** 2))
    print(f"Held-out displacement RMSE: {rmse:.6f}")


if __name__ == "__main__":
    main()
