"""Basic tests: the physics-facing promises of simulate.py, and the
model-comparison plumbing. Standard-library unittest only, no pytest needed.

Run from the repository root::

    python -m unittest discover -s tests -v
"""

import math
import random
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulate import FAULT_TYPES, FEATURES, generate_dataset, simulate_one  # noqa: E402


class TestSimulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = generate_dataset(samples_per_class=40, seed=42)

    def test_dataset_is_balanced(self):
        counts = Counter(row["fault_type"] for row in self.rows)
        self.assertEqual(counts, {name: 40 for name in FAULT_TYPES})

    def test_same_seed_same_data(self):
        again = generate_dataset(samples_per_class=40, seed=42)
        self.assertEqual(self.rows, again)

    def test_different_seed_different_data(self):
        other = generate_dataset(samples_per_class=40, seed=7)
        self.assertNotEqual(self.rows, other)

    def test_features_are_finite_and_non_negative(self):
        for row in self.rows:
            for name in FEATURES:
                self.assertTrue(math.isfinite(row[name]), name)
                self.assertGreaterEqual(row[name], 0.0, name)

    def test_fault_distance_and_resistance_ranges(self):
        for row in self.rows:
            if row["fault_type"] == "NO_FAULT":
                self.assertEqual(row["distance_km"], 0.0)
                self.assertEqual(row["fault_resistance_ohm"], 0.0)
            else:
                self.assertGreaterEqual(row["distance_km"], 5.0)
                self.assertLessEqual(row["distance_km"], 95.0)
                rf_max = 200.0 if row["fault_type"] in ("LG", "LLG") else 30.0
                self.assertGreaterEqual(row["fault_resistance_ohm"], 0.1)
                self.assertLessEqual(row["fault_resistance_ohm"], rf_max)

    def test_unknown_fault_type_is_rejected(self):
        with self.assertRaises(ValueError):
            simulate_one("OPEN_CONDUCTOR", random.Random(1))

    def test_no_fault_voltages_near_one_per_unit(self):
        healthy = [r for r in self.rows if r["fault_type"] == "NO_FAULT"]
        for row in healthy:
            for name in ("Va_pu", "Vb_pu", "Vc_pu"):
                self.assertGreater(row[name], 0.85)
                self.assertLess(row[name], 1.15)


class TestModelComparison(unittest.TestCase):
    def test_three_documented_models(self):
        from compare_models import build_models

        self.assertEqual(
            list(build_models()), ["Random Forest", "SVM (RBF)", "ANN (MLP)"]
        )

    def test_split_is_stratified_and_shared(self):
        from compare_models import load_split

        x_tr, x_te, y_tr, y_te = load_split(samples_per_class=40, seed=42)
        self.assertEqual((len(y_tr), len(y_te)), (150, 50))
        self.assertEqual(Counter(y_te), {name: 10 for name in FAULT_TYPES})
        self.assertEqual(x_tr.shape[1], len(FEATURES))


class TestRobustnessBands(unittest.TestCase):
    def test_band_boundaries(self):
        from robustness import band_index

        self.assertEqual(band_index(0.1), 0)
        self.assertEqual(band_index(0.99), 0)
        self.assertEqual(band_index(1.0), 1)
        self.assertEqual(band_index(30.0), 3)
        self.assertEqual(band_index(200.0), 4)   # top band closed
        self.assertEqual(band_index(0.0), -1)    # NO_FAULT has no Rf
        self.assertEqual(band_index(250.0), -1)

    def test_summary_counts_and_means(self):
        from robustness import summarise_by_band

        rows = summarise_by_band(
            rf=[0.5, 0.5, 150.0],
            correct=[True, False, True],
            abs_error_km=[2.0, 4.0, 9.0],
        )
        self.assertEqual([r["samples"] for r in rows], [2, 0, 0, 0, 1])
        self.assertEqual(rows[0]["accuracy"], 0.5)
        self.assertEqual(rows[0]["mae_km"], 3.0)
        self.assertIsNone(rows[1]["accuracy"])


    def test_accuracy_by_band_for_several_models(self):
        from robustness import accuracy_by_band

        rows = accuracy_by_band(
            rf=[0.5, 0.5, 150.0],
            y_true=["LG", "LL", "LG"],
            predictions_by_model={
                "A": ["LG", "LG", "LG"],
                "B": ["LG", "LL", "LLG"],
            },
        )
        self.assertEqual([r["samples"] for r in rows], [2, 0, 0, 0, 1])
        self.assertEqual(rows[0]["accuracy"], {"A": 0.5, "B": 1.0})
        self.assertEqual(rows[4]["accuracy"], {"A": 1.0, "B": 0.0})
        self.assertEqual(rows[1]["accuracy"], {"A": None, "B": None})


class TestMeasurementNoise(unittest.TestCase):
    def test_zero_noise_is_identity_copy(self):
        import numpy as np

        from robustness import add_measurement_noise

        x = np.array([[1.0, 0.5], [0.0, 2.0]])
        noisy = add_measurement_noise(x, 0.0)
        self.assertTrue(np.array_equal(noisy, x))
        self.assertIsNot(noisy, x)

    def test_noise_is_reproducible_and_non_negative(self):
        import numpy as np

        from robustness import add_measurement_noise

        x = np.ones((50, len(FEATURES)))
        first = add_measurement_noise(x, 0.10, seed=42)
        again = add_measurement_noise(x, 0.10, seed=42)
        other = add_measurement_noise(x, 0.10, seed=7)
        self.assertTrue(np.array_equal(first, again))
        self.assertFalse(np.array_equal(first, other))
        self.assertTrue(np.all(first >= 0.0))
        # 10 % relative noise on ones: std should be near 0.10, not 0 or 1.
        self.assertGreater(first.std(), 0.07)
        self.assertLess(first.std(), 0.13)

    def test_negative_noise_level_is_rejected(self):
        from robustness import add_measurement_noise

        with self.assertRaises(ValueError):
            add_measurement_noise([[1.0]], -0.01)


class TestFigures(unittest.TestCase):
    def test_mae_by_band_centres_and_values(self):
        from figures import mae_by_band

        points = mae_by_band(rf=[0.5, 0.5, 150.0], abs_error_km=[2.0, 4.0, 9.0])
        self.assertEqual(len(points), 2)          # empty bands are skipped
        self.assertAlmostEqual(points[0][0], (0.1 * 1.0) ** 0.5)
        self.assertEqual(points[0][1], 3.0)
        self.assertAlmostEqual(points[1][0], (100.0 * 200.0) ** 0.5)
        self.assertEqual(points[1][1], 9.0)

    def test_figure_files_are_pngs(self):
        from figures import FIGURE_FILES

        self.assertEqual(len(FIGURE_FILES), 3)
        for name in FIGURE_FILES:
            self.assertTrue(name.endswith(".png"), name)


if __name__ == "__main__":
    unittest.main()
