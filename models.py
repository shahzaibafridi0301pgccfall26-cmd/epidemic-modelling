"""Compartmental epidemic models (SIR, SEIR) and numerical solvers.

All models are written as dy/dt = f(t, y, ...) so that the same solvers
work for constant and time-dependent transmission rates beta(t).
Fixed-step solvers (Euler, Heun, RK4) are implemented from scratch;
SciPy's adaptive DOP853 with very tight tolerances is used only as a
"reference solution" to measure their errors.
"""
from __future__ import annotations
import numpy as np
from scipy.integrate import solve_ivp


def _beta(beta, t):
    return beta(t) if callable(beta) else beta


def sir_rhs(t, y, beta, gamma, N):
    S, I, R = y
    new_inf = _beta(beta, t) * S * I / N
    return np.array([-new_inf, new_inf - gamma * I, gamma * I])


def seir_rhs(t, y, beta, sigma, gamma, N):
    S, E, I, R = y
    new_inf = _beta(beta, t) * S * I / N
    return np.array([-new_inf, new_inf - sigma * E, sigma * E - gamma * I, gamma * I])


# ---------------------------------------------------------------- solvers
def euler_step(f, t, y, h):
    return y + h * f(t, y)


def heun_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h, y + h * k1)
    return y + 0.5 * h * (k1 + k2)


def rk4_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + 0.5 * h, y + 0.5 * h * k1)
    k3 = f(t + 0.5 * h, y + 0.5 * h * k2)
    k4 = f(t + h, y + h * k3)
    return y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


STEPPERS = {"euler": euler_step, "heun": heun_step, "rk4": rk4_step}


def integrate(f, y0, t_end, dt, method="rk4"):
    """Fixed-step integration on [0, t_end]. The step is adjusted slightly so
    that an integer number of steps lands exactly on t_end."""
    if method not in STEPPERS:
        raise ValueError(f"method must be one of {sorted(STEPPERS)}")
    if dt <= 0 or t_end <= 0:
        raise ValueError("dt and t_end must be positive")
    n = int(round(t_end / dt))
    h = t_end / n
    step = STEPPERS[method]
    t = np.linspace(0.0, t_end, n + 1)
    Y = np.empty((n + 1, len(y0)))
    Y[0] = y0
    for k in range(n):
        Y[k + 1] = step(f, t[k], Y[k], h)
    return t, Y


def reference_solution(f, y0, t_end, t_eval=None):
    """High-accuracy adaptive solution used as ground truth for error studies."""
    sol = solve_ivp(f, (0.0, t_end), y0, method="DOP853", rtol=1e-13, atol=1e-10,
                    t_eval=t_eval)
    return sol.t, sol.y.T


# ---------------------------------------------------------- convenience API
def run_sir(N=10_000, I0=10, beta=0.3, gamma=0.1, days=160, dt=0.1, method="rk4"):
    if I0 <= 0 or I0 > N:
        raise ValueError("need 0 < I0 <= N")
    if gamma <= 0 or (not callable(beta) and beta < 0):
        raise ValueError("gamma must be > 0 and beta >= 0")
    f = lambda t, y: sir_rhs(t, y, beta, gamma, N)
    t, Y = integrate(f, np.array([N - I0, I0, 0.0]), days, dt, method)
    return {"t": t, "S": Y[:, 0], "I": Y[:, 1], "R": Y[:, 2], "N": N}


def run_seir(N=10_000, I0=10, E0=0, beta=0.3, sigma=0.2, gamma=0.1, days=160,
             dt=0.1, method="rk4"):
    f = lambda t, y: seir_rhs(t, y, beta, sigma, gamma, N)
    t, Y = integrate(f, np.array([N - I0 - E0, E0, I0, 0.0]), days, dt, method)
    return {"t": t, "S": Y[:, 0], "E": Y[:, 1], "I": Y[:, 2], "R": Y[:, 3], "N": N}


def peak(result):
    k = int(np.argmax(result["I"]))
    return float(result["t"][k]), float(result["I"][k])
