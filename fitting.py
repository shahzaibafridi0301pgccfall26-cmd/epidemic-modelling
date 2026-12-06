"""Parameter estimation for the SIR model: nonlinear least squares + bootstrap."""
from __future__ import annotations
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from .models import sir_rhs


def predict_I(theta, t_obs, N, I0):
    beta, gamma = theta
    sol = solve_ivp(lambda t, y: sir_rhs(t, y, beta, gamma, N), (0, t_obs[-1]),
                    [N - I0, I0, 0.0], t_eval=t_obs, method="LSODA", rtol=1e-8, atol=1e-8)
    return sol.y[1]


def fit_sir(t_obs, I_obs, N, I0, theta0=(1.0, 0.3)):
    """Fit (beta, gamma) minimising sum of squared residuals of I(t)."""
    t_obs = np.asarray(t_obs, float)
    I_obs = np.asarray(I_obs, float)
    res = least_squares(lambda th: predict_I(th, t_obs, N, I0) - I_obs, theta0,
                        bounds=([1e-3, 1e-3], [20.0, 20.0]))
    return res


def bootstrap(t_obs, I_obs, N, I0, theta_hat, n_boot=300, seed=0):
    """Residual bootstrap: resample residuals, refit, collect (beta, gamma, R0)."""
    rng = np.random.default_rng(seed)
    fit = predict_I(theta_hat, t_obs, N, I0)
    resid = np.asarray(I_obs) - fit
    out = []
    for _ in range(n_boot):
        y = np.maximum(fit + rng.choice(resid, size=len(resid), replace=True), 0.0)
        r = fit_sir(t_obs, y, N, I0, theta0=theta_hat)
        out.append([r.x[0], r.x[1], r.x[0] / r.x[1]])
    return np.array(out)
