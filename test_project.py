import unittest
import numpy as np
from src.models import run_sir, run_seir, sir_rhs, integrate, reference_solution, peak
from src.analysis import (r0_seir, final_size_fraction, peak_infected_sir,
                          growth_rate_dfe_seir, observed_order)
from src.fitting import fit_sir, predict_I
from src.stochastic import gillespie_sir


class TestModels(unittest.TestCase):
    def test_population_conserved_sir_and_seir(self):
        r = run_sir(days=50, dt=0.1)
        self.assertLess(np.max(np.abs(r["S"] + r["I"] + r["R"] - r["N"])), 1e-8)
        s = run_seir(days=50, dt=0.1)
        self.assertLess(np.max(np.abs(s["S"] + s["E"] + s["I"] + s["R"] - s["N"])), 1e-8)

    def test_compartments_nonnegative(self):
        r = run_sir(days=160, dt=0.1)
        self.assertGreaterEqual(min(r["S"].min(), r["I"].min(), r["R"].min()), -1e-9)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            run_sir(method="wrong")
        with self.assertRaises(ValueError):
            run_sir(I0=0)
        with self.assertRaises(ValueError):
            run_sir(gamma=0)


class TestNumerics(unittest.TestCase):
    def _orders(self):
        N, I0 = 10_000, 10
        f = lambda t, y: sir_rhs(t, y, 0.3, 0.1, N)
        y0 = np.array([N - I0, I0, 0.0])
        _, ref = reference_solution(f, y0, 60.0, t_eval=[60.0])
        dts = np.array([1.0, 0.5, 0.25, 0.125])
        out = {}
        for m in ("euler", "heun", "rk4"):
            e = [np.max(np.abs(integrate(f, y0, 60.0, d, m)[1][-1] - ref[-1])) for d in dts]
            out[m] = observed_order(dts, e)
        return out

    def test_orders_of_accuracy(self):
        o = self._orders()
        self.assertAlmostEqual(o["euler"], 1.0, delta=0.15)
        self.assertAlmostEqual(o["heun"], 2.0, delta=0.2)
        self.assertAlmostEqual(o["rk4"], 4.0, delta=0.3)


class TestTheory(unittest.TestCase):
    def test_r0_next_generation_equals_beta_over_gamma(self):
        self.assertAlmostEqual(r0_seir(0.3, 0.2, 0.1), 3.0, places=10)
        self.assertAlmostEqual(r0_seir(0.5, 1.0, 0.25), 2.0, places=10)

    def test_final_size_matches_simulation(self):
        r = run_sir(N=10_000, I0=10, beta=0.3, gamma=0.1, days=400, dt=0.05)
        self.assertAlmostEqual(r["R"][-1] / r["N"], final_size_fraction(3.0, 0.999), places=4)

    def test_no_epidemic_below_threshold(self):
        self.assertEqual(final_size_fraction(0.8), 0.0)
        self.assertLess(peak(run_sir(beta=0.08, gamma=0.1, days=200))[1], 10.0 + 1e-9)

    def test_analytic_peak(self):
        r = run_sir(N=10_000, I0=10, beta=0.3, gamma=0.1, days=100, dt=0.05)
        self.assertAlmostEqual(peak(r)[1], peak_infected_sir(10_000, 10, 3.0), delta=0.5)

    def test_dfe_stability_threshold(self):
        self.assertLess(growth_rate_dfe_seir(0.09, 0.2, 0.1), 0)    # R0 = 0.9
        self.assertGreater(growth_rate_dfe_seir(0.11, 0.2, 0.1), 0)  # R0 = 1.1


class TestFitting(unittest.TestCase):
    def test_noise_free_recovery(self):
        t = np.arange(0, 81, 2.0)
        y = predict_I((0.3, 0.1), t, 10_000, 10)
        est = fit_sir(t, y, 10_000, 10, theta0=(0.6, 0.3)).x
        np.testing.assert_allclose(est, [0.3, 0.1], rtol=1e-3)


class TestStochastic(unittest.TestCase):
    def test_final_size_bounds_and_reproducible(self):
        a = gillespie_sir(500, 1, 0.3, 0.1, seed=3)[0]
        b = gillespie_sir(500, 1, 0.3, 0.1, seed=3)[0]
        self.assertEqual(a, b)
        self.assertTrue(1 <= a <= 500)

    def test_minor_outbreak_probability(self):
        sizes = [gillespie_sir(500, 1, 0.3, 0.1, seed=s)[0] for s in range(600)]
        p_minor = np.mean(np.array(sizes) < 25)
        self.assertAlmostEqual(p_minor, 1 / 3, delta=0.07)


if __name__ == "__main__":
    unittest.main()
