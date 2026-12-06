"""Run all experiments, save figures to outputs/ and numbers to outputs/results.json."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from src.models import (sir_rhs, seir_rhs, integrate, reference_solution,
                        run_sir, run_seir, peak)
from src.analysis import (r0_seir, final_size_fraction, peak_infected_sir,
                          growth_rate_dfe_seir, observed_order)
from src.fitting import fit_sir, predict_I, bootstrap
from src.stochastic import gillespie_sir

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.25})
RES: dict = {}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ A
def exp_baseline():
    """A. Baseline SIR vs SEIR and agreement with exact analytical results."""
    N, I0, beta, gamma, sigma = 10_000, 10, 0.3, 0.1, 0.2
    sir = run_sir(N, I0, beta, gamma, days=200, dt=0.05)
    seir = run_seir(N, I0, 0, beta, sigma, gamma, days=200, dt=0.05)
    R0 = beta / gamma
    t_pk, i_pk = peak(sir)
    RES["baseline"] = {
        "R0": R0,
        "sir_peak_day": t_pk, "sir_peak_I": i_pk,
        "analytic_peak_I": float(peak_infected_sir(N, I0, R0)),
        "sir_final_size_numeric": float(sir["R"][-1] / N),
        "final_size_analytic": float(final_size_fraction(R0, (N - I0) / N)),
        "seir_peak_day": peak(seir)[0], "seir_peak_I": peak(seir)[1],
        "conservation_error_sir": float(np.max(np.abs(sir["S"] + sir["I"] + sir["R"] - N))),
        "conservation_error_seir": float(np.max(np.abs(seir["S"] + seir["E"] + seir["I"] + seir["R"] - N))),
    }
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(sir["t"], sir["I"], label="SIR  I(t)")
    ax.plot(seir["t"], seir["I"], label="SEIR I(t) (latent period 5 d)")
    ax.plot(seir["t"], seir["E"], "--", label="SEIR E(t)")
    ax.axhline(RES["baseline"]["analytic_peak_I"], color="k", ls=":", label="exact SIR peak (analytic)")
    ax.set(xlabel="Time (days)", ylabel="People", title="Baseline: SIR vs SEIR (RK4, dt=0.05)")
    ax.legend()
    save(fig, "01_baseline_sir_seir.png")


# ------------------------------------------------------------------ B
def exp_convergence():
    """B. Verify empirical order of accuracy of Euler, Heun, RK4."""
    N, I0, beta, gamma, T = 10_000, 10, 0.3, 0.1, 60.0
    f = lambda t, y: sir_rhs(t, y, beta, gamma, N)
    y0 = np.array([N - I0, I0, 0.0])
    _, ref = reference_solution(f, y0, T, t_eval=[T])
    ref = ref[-1]
    dts = np.array([1.0, 0.5, 0.25, 0.125, 0.0625])
    errs = {}
    for m in ["euler", "heun", "rk4"]:
        errs[m] = []
        for dt in dts:
            _, Y = integrate(f, y0, T, dt, m)
            errs[m].append(float(np.max(np.abs(Y[-1] - ref))))
    # slopes: use only the asymptotic range (error well above round-off)
    orders = {m: observed_order(dts, errs[m]) for m in errs}
    RES["convergence"] = {"dts": dts.tolist(), "errors": errs, "observed_order": orders,
                          "theoretical_order": {"euler": 1, "heun": 2, "rk4": 4}}
    fig, ax = plt.subplots(figsize=(7, 5))
    for m, mk in zip(errs, "osd"):
        ax.loglog(dts, errs[m], mk + "-", label=f"{m}: observed order {orders[m]:.2f}")
    ax.set(xlabel="step size dt (days)", ylabel="max-norm error at t=60 (people)",
           title="Convergence study vs DOP853 reference")
    ax.legend()
    save(fig, "02_convergence_orders.png")


# ------------------------------------------------------------------ C
def exp_stability():
    """C. Disease-free equilibrium: sign of dominant eigenvalue flips at R0=1,
    and early growth of the simulated epidemic matches it."""
    sigma, gamma, N = 0.2, 0.1, 1_000_000
    betas = np.linspace(0.02, 0.4, 60)
    R0s = np.array([r0_seir(b, sigma, gamma) for b in betas])
    r_lin = np.array([growth_rate_dfe_seir(b, sigma, gamma) for b in betas])
    crossing = float(np.interp(0.0, r_lin, R0s))
    # compare linear growth rate to simulated early growth for beta=0.3
    beta = 0.3
    sim = run_seir(N, 1, 0, beta, sigma, gamma, days=60, dt=0.05)
    mask = (sim["t"] > 25) & (sim["t"] < 40)       # after transients, S ~ N
    r_sim = np.polyfit(sim["t"][mask], np.log(sim["I"][mask]), 1)[0]
    RES["stability"] = {"R0_at_zero_growth": crossing,
                        "r_linear_beta0.3": growth_rate_dfe_seir(beta, sigma, gamma),
                        "r_simulated_beta0.3": float(r_sim)}
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.plot(R0s, r_lin)
    ax.axhline(0, color="k", lw=0.8); ax.axvline(1, color="r", ls="--", label="R0 = 1")
    ax.set(xlabel="R0 (next-generation matrix)", ylabel="growth rate r (1/day)",
           title="Stability of the disease-free equilibrium (SEIR)")
    ax.legend()
    save(fig, "03_dfe_stability.png")


# ------------------------------------------------------------------ D
def exp_fit_real():
    """D. Fit SIR to the 1978 English boarding-school influenza outbreak."""
    d = np.genfromtxt("data/boarding_school_influenza_1978.csv", delimiter=",", names=True)
    t, I = d["day"], d["in_bed"]
    N, I0 = 763, I[0]
    res = fit_sir(t, I, N, I0)
    beta, gamma = res.x
    boot = bootstrap(t, I, N, I0, res.x, n_boot=300, seed=1)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    rmse = float(np.sqrt(np.mean(res.fun ** 2)))
    RES["fit_school"] = {"N": N, "beta": beta, "gamma": gamma, "R0": beta / gamma,
                         "beta_CI95": [lo[0], hi[0]], "gamma_CI95": [lo[1], hi[1]],
                         "R0_CI95": [lo[2], hi[2]], "rmse": rmse,
                         "infectious_period_days": 1 / gamma,
                         "corr_beta_gamma": float(np.corrcoef(boot[:, 0], boot[:, 1])[0, 1])}
    tt = np.linspace(0, t[-1], 200)
    curves = np.array([predict_I(b[:2], tt, N, I0) for b in boot[:100]])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    ax[0].fill_between(tt, *np.percentile(curves, [2.5, 97.5], axis=0), alpha=0.25, label="bootstrap 95% band")
    ax[0].plot(tt, predict_I(res.x, tt, N, I0), label="SIR fit")
    ax[0].plot(t, I, "ko", label="observed (in bed)")
    ax[0].set(xlabel="Day", ylabel="Boys in bed", title="SIR fit: 1978 boarding-school influenza")
    ax[0].legend()
    ax[1].scatter(boot[:, 0], boot[:, 1], s=8, alpha=0.5)
    ax[1].plot(beta, gamma, "r*", ms=14, label="estimate")
    ax[1].set(xlabel="beta (1/day)", ylabel="gamma (1/day)", title="Bootstrap: parameter correlation")
    ax[1].legend()
    save(fig, "04_fit_school_influenza.png")


# ------------------------------------------------------------------ E
def exp_synthetic_recovery():
    """E. Validate the estimator: simulate data with KNOWN parameters + Poisson
    noise, refit 150 times, measure bias and RMSE."""
    N, I0, beta, gamma = 10_000, 10, 0.3, 0.1
    t = np.arange(0, 81, 2.0)
    truth = predict_I((beta, gamma), t, N, I0)
    rng = np.random.default_rng(7)
    est = []
    for _ in range(150):
        y = rng.poisson(truth).astype(float)
        est.append(fit_sir(t, y, N, I0, theta0=(0.5, 0.2)).x)
    est = np.array(est)
    R0e = est[:, 0] / est[:, 1]
    RES["synthetic_recovery"] = {
        "true": {"beta": beta, "gamma": gamma, "R0": beta / gamma},
        "mean_est": {"beta": float(est[:, 0].mean()), "gamma": float(est[:, 1].mean()), "R0": float(R0e.mean())},
        "rel_rmse_pct": {"beta": float(100 * np.sqrt(np.mean((est[:, 0] - beta) ** 2)) / beta),
                         "gamma": float(100 * np.sqrt(np.mean((est[:, 1] - gamma) ** 2)) / gamma),
                         "R0": float(100 * np.sqrt(np.mean((R0e - 3) ** 2)) / 3)}}
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(est[:, 0], est[:, 1], s=10, alpha=0.6, label="150 noisy refits")
    ax.plot(beta, gamma, "r*", ms=15, label="truth")
    ax.set(xlabel="beta", ylabel="gamma", title="Parameter recovery from Poisson-noise data")
    ax.legend()
    save(fig, "05_synthetic_recovery.png")


# ------------------------------------------------------------------ F
def exp_stochastic():
    """F. Stochastic SIR: probability of a minor outbreak vs 1/R0 (branching
    process theory) and final size of major outbreaks vs deterministic."""
    N, beta, gamma, I0, runs = 2_000, 0.3, 0.1, 1, 2_000
    R0 = beta / gamma
    sizes = np.array([gillespie_sir(N, I0, beta, gamma, seed=s)[0] for s in range(runs)])
    minor = sizes < 0.05 * N
    major = sizes[~minor]
    RES["stochastic"] = {
        "N": N, "runs": runs, "R0": R0,
        "P_minor_sim": float(minor.mean()), "P_minor_theory_(1/R0)^I0": float((1 / R0) ** I0),
        "major_mean_final_fraction": float(major.mean() / N),
        "deterministic_final_fraction": float(final_size_fraction(R0, (N - I0) / N)),
    }
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for s in range(25):
        _, traj = gillespie_sir(N, I0, beta, gamma, seed=1000 + s, record=True)
        tt, ii = zip(*traj)
        ax[0].step(tt, ii, where="post", lw=0.8, alpha=0.7)
    det = run_sir(N, I0, beta, gamma, days=160, dt=0.05)
    ax[0].plot(det["t"], det["I"], "k", lw=2.2, label="deterministic")
    ax[0].set(xlabel="Day", ylabel="Infectious", title="25 stochastic runs (I0=1, N=2000)")
    ax[0].legend()
    ax[1].hist(sizes / N, bins=40)
    ax[1].set(xlabel="final fraction infected", ylabel="runs", title="Minor vs major outbreaks")
    save(fig, "06_stochastic.png")


# ------------------------------------------------------------------ G
def exp_intervention():
    """G. Time-dependent beta(t): effect of WHEN a 50% contact reduction starts."""
    N, I0, beta0, gamma, eff = 10_000, 10, 0.3, 0.1, 0.5
    starts = np.arange(0, 61, 5)
    peaks, finals = [], []
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for tc in starts:
        b = lambda t, tc=tc: beta0 * (1 - eff / (1 + np.exp(-(t - tc) / 1.0)))
        r = run_sir(N, I0, b, gamma, days=300, dt=0.05)
        peaks.append(peak(r)[1]); finals.append(r["R"][-1] / N)
        if tc in (0, 20, 40, 60):
            ax[0].plot(r["t"], r["I"], label=f"start day {tc}")
    ax[0].set(xlabel="Day", ylabel="Infectious", xlim=(0, 200),
              title="50% transmission reduction, different start days"); ax[0].legend()
    ax[1].plot(starts, np.array(peaks) / N * 100, "o-", label="peak (% of pop.)")
    ax[1].plot(starts, np.array(finals) * 100, "s-", label="final size (% of pop.)")
    ax[1].set(xlabel="intervention start day", ylabel="%", title="Timing matters"); ax[1].legend()
    save(fig, "07_intervention_timing.png")
    RES["intervention"] = {"effect": eff, "start_days": starts.tolist(),
                           "peak_I": [float(x) for x in peaks], "final_fraction": [float(x) for x in finals],
                           "note": "with R0_eff=1.5 after intervention, final size falls but epidemic is not prevented"}


if __name__ == "__main__":
    for fn in (exp_baseline, exp_convergence, exp_stability, exp_fit_real,
               exp_synthetic_recovery, exp_stochastic, exp_intervention):
        print("running", fn.__name__, "...", flush=True)
        fn()
    with open(OUT / "results.json", "w") as fh:
        json.dump(RES, fh, indent=2)
    print(json.dumps(RES, indent=2))
