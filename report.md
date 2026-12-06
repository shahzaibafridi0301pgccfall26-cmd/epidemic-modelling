# Mathematical Modelling of Epidemic Dynamics: ODE Models, Numerical Analysis and Parameter Estimation

All numbers below are produced by `python main.py` (see `outputs/results.json`).
Parameters in Sections 3–5 and 7 are illustrative; Section 6 uses a real outbreak data set.

## 1. Aim
Build SIR and SEIR models, implement and verify the numerical solvers myself, validate them against exact analytical results, estimate parameters from data with uncertainty, and study stochastic effects and the timing of interventions.

## 2. Models
With N = S+I+R constant: S' = -βSI/N, I' = βSI/N - γI, R' = γI.
SEIR adds a latent class E with rate σ: S' = -βSI/N, E' = βSI/N - σE, I' = σE - γI, R' = γI.
R0 is computed with the next-generation matrix method, K = F V⁻¹ (van den Driessche & Watmough, 2002); for both models R0 = β/γ, confirmed numerically for the SEIR matrices.

## 3. Numerical methods and verification
Forward Euler, Heun (RK2) and classical RK4 are implemented from scratch for dy/dt = f(t, y), so time-dependent β(t) is supported. Error is measured against SciPy's DOP853 (rtol 1e-13) at t = 60, β=0.3, γ=0.1, N=10,000.

| dt | Euler | Heun | RK4 |
|---|---|---|---|
| 1.0 | 142.5 | 14.66 | 2.3e-2 |
| 0.5 | 67.7 | 3.88 | 1.6e-3 |
| 0.25 | 33.0 | 1.00 | 1.0e-4 |
| 0.125 | 16.3 | 0.253 | 6.5e-6 |
| 0.0625 | 8.11 | 0.0638 | 4.1e-7 |

Observed orders from a log–log fit: **Euler 1.03, Heun 1.96, RK4 3.95**, matching theory (1, 2, 4). RK4 at dt = 1 is already more accurate than Euler at dt = 0.0625 by a factor of about 350, so for this problem RK4 is far more efficient per unit of accuracy. (Fig. `02_convergence_orders.png`)

## 4. Validation against exact analytical results (baseline: β=0.3, γ=0.1, I(0)=10)
| Quantity | Numerical | Analytical |
|---|---|---|
| Peak infectious | 3007.960 | 3007.961 (first integral I + S − (N/R0) ln S) |
| Final epidemic size | 94.055 % | 94.055 % (root of s = s0·exp(−R0(1−s))) |
| Max population conservation error | 1.8e-11 | 0 |

Peak day is 38.4. SEIR with latent rate σ = 0.2 (5-day latent period) has the same R0 but a later (day 74.4) and lower (1,967) peak, showing that R0 alone does not determine timing or peak height. (Fig. `01_baseline_sir_seir.png`)

## 5. Stability of the disease-free equilibrium
Linearising the SEIR infected subsystem at S = N gives J = [[−σ, β],[σ, −γ]]. Its dominant eigenvalue changes sign exactly at R0 = 1 (numerically 1.0002). For β = 0.3 the predicted early growth rate is r = 0.1000/day and the growth rate measured from a simulation is 0.09999/day. (Fig. `03_dfe_stability.png`)

## 6. Parameter estimation from data
**Real data.** The 1978 English boarding-school influenza outbreak (N = 763; number of boys in bed per day, 14 days), fitted with a nonlinear least-squares SIR (I(0) fixed at the first observation, treating "in bed" as the infectious class). Residual bootstrap, 300 resamples:

| Parameter | Estimate | 95 % bootstrap interval |
|---|---|---|
| β (1/day) | 1.70 | 1.66 – 1.76 |
| γ (1/day) | 0.447 (infectious period ≈ 2.2 d) | 0.429 – 0.485 |
| R0 | 3.80 | 3.53 – 3.96 |

RMSE = 16.6 boys. These values are close to those usually reported for this data set (β ≈ 1.7, γ ≈ 0.45).

**Estimator validation on synthetic data.** Data were simulated with known β=0.3, γ=0.1 plus Poisson noise and re-fitted 150 times: mean estimates 0.2998 and 0.0999 (R0 = 3.0001), relative RMSE 0.18 %, 0.50 % and 0.43 % for β, γ, R0. The estimator is therefore essentially unbiased in this idealised setting (when the model is correct). (Figs. `04_…`, `05_…`)

## 7. Stochastic model
A Gillespie simulation (N = 2000, I(0) = 1, 2,000 runs) gives probability of a minor outbreak **0.329** versus the branching-process prediction (1/R0)^I0 = **0.333**. Major outbreaks infect on average 94.02 % of the population versus the deterministic 94.05 %. So the ODE describes the average large outbreak well but cannot represent the roughly one-in-three chance of early extinction. (Fig. `06_stochastic.png`)

## 8. Time-dependent transmission: timing of an intervention
A smooth 50 % reduction of β (R0_eff = 1.5 afterwards) starting on day t_c:

| Start day | Peak infectious | Final size |
|---|---|---|
| 0 | 638 | 58.4 % |
| 20 | 893 | 62.2 % |
| 40 | 2,987 | 85.0 % |
| 60 | 3,008 | 92.6 % |

Starting early cuts the peak by about 79 % relative to no intervention; starting after the natural peak changes the final size only slightly. A reduction that keeps R0_eff > 1 delays and flattens the epidemic but does not stop it. (Fig. `07_intervention_timing.png`)

## 9. Limitations
- The SIR model fits the rise and peak of the school outbreak well but overestimates the tail (days 11–13), so the model is misspecified there. The bootstrap intervals reflect observation noise only, not model error, and are therefore optimistic.
- "In bed" is a proxy for the infectious class; N is treated as a closed, fully susceptible population; I(0) was fixed rather than estimated.
- Only (β, γ) were estimated; with 14 points, richer models (SEIR) would be poorly identifiable.
- The intervention experiment is a stylised scenario, not a policy recommendation. This is an educational project, not a forecasting tool.

## 10. Possible extensions
Estimate σ and I(0) and test identifiability by profile likelihood; fit a time-varying β(t); age-structured or network models; Bayesian inference (MCMC); a second real data set.
