"""Phi_AR, susceptibility, avalanches, AUC and calibration helpers on synthetic data."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.epistemology.credence import calibration_items, calibration_summary, sleeping_beauty_items  # noqa: E402
from src.metrics.criticality import (  # noqa: E402
    avalanche_sizes,
    compute_susceptibility,
    discrimination_auc,
    fit_avalanche_power_law,
)
from src.metrics.integration import PCAProjector, lagged_mutual_information, phi_wms  # noqa: E402


def _var_process(coupling: float, n_steps: int = 4000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = np.array([[0.4, coupling, 0.0, 0.0],
                  [coupling, 0.4, 0.0, 0.0],
                  [0.0, 0.0, 0.4, coupling],
                  [0.0, 0.0, coupling, 0.4]])
    a[0, 3] = a[3, 0] = coupling   # couple the two pairs into one system
    x = np.zeros((n_steps, 4))
    for t in range(1, n_steps):
        x[t] = x[t - 1] @ a.T + rng.standard_normal(4)
    return x


def _cross_coupled(n_steps: int = 4000, seed: int = 0) -> np.ndarray:
    """x1_t = 0.8 x2_{t-1} + e, x2_t = 0.8 x1_{t-1} + e: all predictive information crosses the cut."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n_steps, 2))
    for t in range(1, n_steps):
        x[t] = 0.8 * x[t - 1, ::-1] + rng.standard_normal(2)
    return x


class TestPhiWMS(unittest.TestCase):
    def test_independent_units_have_near_zero_phi(self):
        rng = np.random.default_rng(0)
        traj = [rng.standard_normal((400, 4)) for _ in range(5)]
        self.assertLess(abs(phi_wms(traj)["phi_wms"]), 0.02)

    def test_cross_coupled_process_has_positive_phi(self):
        self.assertGreater(phi_wms([_cross_coupled()])["phi_wms"], 0.3)

    def test_phi_invariant_to_global_rescaling(self):
        x = _var_process(0.3)
        self.assertAlmostEqual(phi_wms([x])["phi_wms"], phi_wms([0.05 * x])["phi_wms"], places=6)

    def test_mutual_information_positive_for_autocorrelated_series(self):
        x = _var_process(0.0)
        self.assertGreater(lagged_mutual_information(x[:-1], x[1:]), 0.1)

    def test_pca_projector_shape(self):
        states = np.random.default_rng(1).standard_normal((50, 16))
        self.assertEqual(PCAProjector(states, k=6)(states).shape, (50, 6))


class TestCriticalityAdditions(unittest.TestCase):
    def test_susceptibility_zero_for_constant_activity(self):
        self.assertAlmostEqual(compute_susceptibility(np.full(20, 0.3), 100), 0.0, places=9)

    def test_avalanche_sizes_split_on_silence(self):
        raster = np.array([[1, 0], [1, 1], [0, 0], [0, 1], [0, 0]])
        self.assertEqual(avalanche_sizes(raster, axis=0).tolist(), [3, 1])

    def test_power_law_fit_recovers_exponent_roughly(self):
        rng = np.random.default_rng(0)
        sizes = np.floor((1 - rng.random(5000)) ** (-1 / 1.5) + 0.5).astype(int)
        # The continuous approximation of the discrete MLE is biased for small s_min (Clauset et al. 2009).
        self.assertAlmostEqual(fit_avalanche_power_law(sizes, s_min=6)["tau"], 2.5, delta=0.15)

    def test_auc(self):
        self.assertEqual(discrimination_auc(np.array([0, 1]), np.array([2, 3])), 1.0)
        self.assertEqual(discrimination_auc(np.array([1, 1]), np.array([1, 1])), 0.5)
        self.assertTrue(np.isnan(discrimination_auc(np.array([0.0, 1.0]), np.array([np.nan, 2.0]))))


class TestCredenceHelpers(unittest.TestCase):
    def test_item_sets(self):
        sb = sleeping_beauty_items()
        self.assertEqual(sum(i.family == "sleeping_beauty" for i in sb), 9)
        cal = calibration_items(50, seed=3)
        self.assertEqual(len(cal), 50)
        for item in cal:
            self.assertEqual(len(set(item.options)), 4)
            self.assertIn(item.correct, range(4))

    def test_calibration_summary_perfect(self):
        probs = np.eye(4)[[0, 1, 2, 3]]
        s = calibration_summary(probs, np.array([0, 1, 2, 3]))
        self.assertEqual((s["accuracy"], s["brier"], s["ece"]), (1.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
