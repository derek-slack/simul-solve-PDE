"""Oscillator data for the tests, without the plotting imports of src_old/generateData.py."""

import numpy as np


def oscillator_exact(t, mu=4.0, k=400.0):
    d, w0 = mu / 2, np.sqrt(k)
    w = np.sqrt(w0 ** 2 - d ** 2)
    phi = np.arctan(-d / w)
    A = 1 / (2 * np.cos(phi))
    return np.exp(-d * t) * 2 * A * np.cos(phi + w * t)


def oscillator_data(m=1.0, mu=4.0, k=400.0, seed=0):
    d, w0 = mu / 2, np.sqrt(k)
    w = np.sqrt(w0 ** 2 - d ** 2)
    phi = np.arctan(-d / w)
    A = 1 / (2 * np.cos(phi))

    def y(t):
        return np.exp(-d * t) * 2 * A * np.cos(phi + w * t)

    rng = np.random.default_rng(seed)
    t_data = np.linspace(0, 1 / 3, 11)
    y_data = y(t_data) + rng.normal(0, 1e-3, t_data.size)
    t_phys = np.linspace(0, 1, 31)

    # Crank-Nicolson forward solve with the initial-guess parameters, as in the original example
    mu_g, k_g, dt = 3.5, 390.0, t_phys[1] - t_phys[0]
    Am = np.array([[1, -dt / 2], [k_g * dt / 2 * m, mu_g * dt / 2 * m + 1]])
    Bm = np.array([[1, dt / 2], [-k_g * dt / 2 * m, 1 - mu_g * dt / 2 * m]])
    X = np.zeros((2, t_phys.size))
    X[:, 0] = [1, 0]
    for i in range(t_phys.size - 1):
        X[:, i + 1] = np.linalg.solve(Am, Bm @ X[:, i])
    return t_data, y_data, t_phys, X
