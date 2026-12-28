"""Meaningful support, calibration and protocol invariants using development seeds."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from electoral_profiles import adjusted_rand_index, fit_profiles, validate_ranked_shares
from electoral_profiles.benchmark import (
    calibrate_reference, evaluate_protocol, generate_profiles,
    load_benchmark_config, run_benchmark,
)


class BenchmarkTests(unittest.TestCase):
    def test_variable_support_is_balanced_preserved_and_reproducible(self):
        x, counts, labels = generate_profiles("continuous_dirichlet", n=48,
                                              candidate_count="variable", seed=1729)
        validate_ranked_shares(x, counts)
        self.assertIsNone(labels)
        self.assertEqual(np.bincount(counts)[2:].tolist(), [12, 12, 12, 12])
        self.assertTrue(all(np.all(x[i, m:] == 0) and np.all(x[i, :m] > 0)
                            for i, m in enumerate(counts)))
        y, other_counts, _ = generate_profiles("continuous_dirichlet", n=48,
                                              candidate_count="variable", seed=1729)
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(counts, other_counts)

    def test_planted_plurality_profiles_are_recoverable(self):
        x, counts, labels = generate_profiles("separated", n=80, candidate_count=4, seed=1729)
        self.assertTrue(np.any(x[labels == 1, 0] < .5))
        self.assertEqual(len(np.unique(labels)), 2)
        fit = fit_profiles(x, method="pam", representation="sqrt", k=2)
        self.assertGreater(adjusted_rand_index(labels, fit.labels), .9)
        validate_ranked_shares(x, counts)

    def test_imbalance_has_declared_exact_group_sizes(self):
        _, _, labels = generate_profiles("imbalanced", n=100, seed=1729)
        self.assertEqual(np.bincount(labels).tolist(), [85, 15])

    def test_invalid_generator_inputs_are_rejected(self):
        for kwargs in ({"scenario": "unknown"},
                       {"scenario": "separated", "candidate_count": 6},
                       {"scenario": "separated", "separation": 1.1},
                       {"scenario": "separated", "n": 7}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                generate_profiles(**kwargs)

    def test_reference_calibration_is_reproducible(self):
        first = calibrate_reference([3] * 12, ks=(2,), replicates=3, seed=1729)
        second = calibrate_reference([3] * 12, ks=(2,), replicates=3, seed=1729)
        self.assertEqual(first, second)
        self.assertEqual(len(first["statistics"]), 3)
        for bad in (0, 1.5, True):
            with self.subTest(replicates=bad), self.assertRaises(ValueError):
                calibrate_reference([3] * 12, replicates=bad)

    def test_tail_probability_repeats_entire_search_and_has_finite_resolution(self):
        x, counts, _ = generate_profiles("separated", n=16, seed=1729)
        calibration = {"candidate_counts": counts.tolist(), "ks": [2], "method": "pam",
                       "n_init": 2, "statistics": [-1, -1, -1]}
        result = evaluate_protocol(x, counts, calibration, seed=1730,
                                   stability_resamples=2, alpha=.3)
        self.assertEqual(result["reference_tail_probability"], .25)
        self.assertEqual(result["reference_tail_resolution"], .25)
        self.assertTrue(result["decisions"]["reference_screen"])
        self.assertIn(result["status"], {"supported_under_declared_checks", "unstable",
                                         "representation_sensitive"})
        json.dumps(result, allow_nan=False)

    def test_fractional_counts_and_invalid_calibrations_are_not_silently_accepted(self):
        x, counts, _ = generate_profiles("separated", n=12, seed=1729)
        calibration = {"candidate_counts": counts.tolist(), "ks": [2], "method": "pam",
                       "n_init": 2, "statistics": [.1, .2]}
        with self.assertRaises(ValueError):
            evaluate_protocol(x, counts.astype(float) + .8, calibration)
        for statistics in ([], [np.nan], [[.1, .2]]):
            wrong = dict(calibration, statistics=statistics)
            with self.subTest(statistics=statistics), self.assertRaises(ValueError):
                evaluate_protocol(x, counts, wrong)

    def test_joint_rule_can_abstain_when_reference_is_compatible(self):
        x, counts, _ = generate_profiles("continuous_dirichlet", n=12, seed=1729)
        calibration = {"candidate_counts": counts.tolist(), "ks": [2], "method": "pam",
                       "n_init": 2, "statistics": [1, 1, 1]}
        result = evaluate_protocol(x, counts, calibration, seed=1730, stability_resamples=2)
        self.assertEqual(result["status"], "no_supported_grouping")
        self.assertFalse(result["decisions"]["joint_protocol"])

    def test_benchmark_smoke_uses_development_seed_and_records_every_rule(self):
        config = copy.deepcopy(load_benchmark_config())
        config["cases"] = config["cases"][:1]
        config["ks"] = [2]
        with tempfile.TemporaryDirectory() as directory:
            result = run_benchmark(output=directory, config=config, seed=1731, n=12,
                                   repeats=1, reference_replicates=3, stability_resamples=2)
            self.assertEqual(len(result["summary"]), 4)
            self.assertEqual(len(result["runs"]), 4)
            self.assertEqual(len(result["calibrations"]), 1)
            self.assertEqual(result["effective_config"]["evaluation_seed"], 1731)
            self.assertTrue((Path(directory) / "benchmark_summary.csv").exists())
            self.assertTrue((Path(directory) / "benchmark_results.json").exists())
            json.dumps(result, allow_nan=False)

    def test_installed_package_has_bundled_default_configuration(self):
        with mock.patch.object(Path, "exists", return_value=False):
            config = load_benchmark_config()
        self.assertEqual(config["n"], 48)
        self.assertEqual(len(config["cases"]), 9)
        self.assertNotEqual(config["calibration_seed"], config["evaluation_seed"])


if __name__ == "__main__":
    unittest.main()
