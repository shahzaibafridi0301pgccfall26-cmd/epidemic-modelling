# Epidemic Modelling: ODEs, Numerical Analysis, Parameter Estimation and Stochastic Simulation

A mathematical modelling project built around SIR/SEIR epidemic models. It goes beyond "simulate and plot":
solvers are implemented from scratch and **verified** (order of accuracy, exact analytical results), parameters are
**estimated from real data with uncertainty**, the estimator is **validated on synthetic data**, and ODE results are
compared with a **stochastic** model.

**Full results and discussion: [report.md](report.md)**

## What is in it
| Topic | Where | Key result |
|---|---|---|
| SIR, SEIR models, time-dependent β(t) | `src/models.py` | population conserved to ~1e-11 |
| Euler, Heun, RK4 (own implementation) | `src/models.py` | observed orders 1.03 / 1.96 / 3.95 |
| R0 via next-generation matrix, final size, exact peak, DFE stability | `src/analysis.py` | numerics match theory to 4–7 digits |
| Least-squares fit + residual bootstrap | `src/fitting.py` | school flu: R0 ≈ 3.8 (95% CI 3.5–4.0) |
| Gillespie stochastic SIR | `src/stochastic.py` | P(minor outbreak) 0.329 vs theory 0.333 |
| Intervention timing | `main.py` | early start cuts peak ~79 % |
| Tests (12) | `tests/` | `python -m unittest discover -s tests -v` |

## Run
```bash
pip install -r requirements.txt
python main.py                              # ~1 min; writes outputs/*.png and outputs/results.json
python -m unittest discover -s tests -v
```

## Figures (`outputs/`)
`01_baseline_sir_seir` · `02_convergence_orders` · `03_dfe_stability` · `04_fit_school_influenza` ·
`05_synthetic_recovery` · `06_stochastic` · `07_intervention_timing`

## Data
`data/boarding_school_influenza_1978.csv`: daily number of boys in bed during a 14-day influenza outbreak in an
English boarding school with 763 boys (*BMJ* 1978; also distributed in the R package `outbreaks`).
The fitted parameters (β ≈ 1.7, γ ≈ 0.45) are in line with those commonly reported for this data set.

## Limitations
Educational project, not a forecasting tool. SIR misfits the tail of the school data; bootstrap intervals capture
noise but not model error. See report Section 9.

## Structure
```
main.py   report.md   README.md   LICENSE   requirements.txt   .github/workflows/tests.yml
src/{models,analysis,fitting,stochastic}.py
tests/test_project.py
data/boarding_school_influenza_1978.csv
outputs/   (figures + results.json)
```

## References
- Kermack, W. O., McKendrick, A. G. (1927). A contribution to the mathematical theory of epidemics. *Proc. R. Soc. A* 115, 700–721.
- van den Driessche, P., Watmough, J. (2002). Reproduction numbers and sub-threshold endemic equilibria for compartmental models of disease transmission. *Math. Biosci.* 180, 29–48.
- Gillespie, D. T. (1977). Exact stochastic simulation of coupled chemical reactions. *J. Phys. Chem.* 81, 2340–2361.
- Hairer, E., Nørsett, S. P., Wanner, G. *Solving Ordinary Differential Equations I* (DOP853 and Runge–Kutta theory).
- Anonymous (1978). Influenza in a boarding school. *British Medical Journal* 1, 587.

## License
MIT, see [LICENSE](LICENSE).
