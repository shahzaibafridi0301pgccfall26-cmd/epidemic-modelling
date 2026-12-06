"""Analytical results used to validate and interpret the numerical solutions."""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq


def r0_next_generation(F, V):
    """R0 = spectral radius of the next-generation matrix F V^{-1}
    (van den Driessche & Watmough, 2002)."""
    K = np.asarray(F, float) @ np.linalg.inv(np.asarray(V, float))
    return float(np.max(np.abs(np.linalg.eigvals(K))))


def r0_seir(beta, sigma, gamma):
    """Infected compartments (E, I): F = [[0, beta],[0, 0]], V = [[sigma, 0],[-sigma, gamma]]."""
    F = [[0.0, beta], [0.0, 0.0]]
    V = [[sigma, 0.0], [-sigma, gamma]]
    return r0_next_generation(F, V)


def final_size_fraction(R0, s0=1.0):
    """Final attack fraction z = 1 - S_inf/N of the SIR model with R(0)=0.
    Solves S_inf/N = s0 * exp(-R0 * (1 - S_inf/N)) in (0, 1/R0)."""
    if R0 <= 1:
        return 0.0
    g = lambda s: s - s0 * np.exp(-R0 * (1.0 - s))
    s_inf = brentq(g, 1e-14, 1.0 / R0)
    return 1.0 - s_inf


def peak_infected_sir(N, I0, R0):
    """Exact maximum of I(t) for the SIR model with R(0)=0, from the first
    integral I + S - (N/R0) ln S = const evaluated at S = N/R0."""
    S0 = N - I0
    return I0 + S0 - N / R0 + (N / R0) * np.log(N / (R0 * S0))


def growth_rate_dfe_seir(beta, sigma, gamma):
    """Dominant eigenvalue of the linearised (E, I) system at the
    disease-free equilibrium: the early exponential growth rate r."""
    J = np.array([[-sigma, beta], [sigma, -gamma]])
    return float(np.max(np.linalg.eigvals(J).real))


def observed_order(dts, errors):
    """Least-squares slope of log(error) vs log(dt) = empirical order of accuracy."""
    p = np.polyfit(np.log(dts), np.log(errors), 1)
    return float(p[0])
