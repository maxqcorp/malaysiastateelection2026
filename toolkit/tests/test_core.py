"""Small, independently assessable invariants for the public computational API."""
import csv
import itertools
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from electoral_profiles import (
    adjusted_rand_index, compare_profiles, distance_matrix, fit_profiles,
    from_candidate_csv, hellinger_distances, silhouette, validate_ranked_shares,
)


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[.91,.09,0],[.89,.11,0],[.52,.48,0],[.51,.49,0],[.4,.35,.25],[.39,.36,.25]])

    def test_validation_preserves_absent_and_zero_vote_contestant_distinction(self):
        values = [[1,0,0],[.6,.4,0]]
        checked = validate_ranked_shares(values, [3,2])
        self.assertTrue(np.array_equal(checked, values))
        with self.assertRaisesRegex(ValueError, "beyond"):
            validate_ranked_shares([[.6,.3,.1]], [2])

    def test_invalid_compositions_are_rejected(self):
        for invalid in ([[60,40]], [[.4,.6]], [[np.nan,0]], [[1.1,-.1]], [], [1,0]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_ranked_shares(invalid)

    def test_csv_zero_vote_candidate_is_counted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"candidates.csv"
            path.write_text("contest_id,candidate,votes,state\na,A,10,S\na,B,0,S\na,C,0,S\nb,D,6,T\nb,E,4,T\n")
            data = from_candidate_csv(path)
            self.assertEqual(data.candidate_counts.tolist(), [3,2])
            self.assertEqual(data.shares.tolist(), [[1,0,0],[.6,.4,0]])
            self.assertEqual(data.states, ["S","T"])
            json.dumps(data.to_dict(), allow_nan=False)

    def test_csv_duplicates_and_incomplete_records_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"candidates.csv"
            for content in ("contest_id,candidate,votes\na,A,1\na,A,2\n", "contest_id,candidate,votes\na,A,1.5\n", "contest_id,candidate,votes\na,A,0\n", "contest_id,candidate,votes\na,A\n"):
                path.write_text(content)
                with self.subTest(content=content), self.assertRaises(ValueError):
                    from_candidate_csv(path)

    def test_hellinger_matches_manual_formula(self):
        expected = math.sqrt(((math.sqrt(.91)-math.sqrt(.52))**2+(math.sqrt(.09)-math.sqrt(.48))**2)/2)
        self.assertAlmostEqual(hellinger_distances(self.x)[0,2], expected)

    def test_pam_reaches_exhaustive_optimum_for_small_separated_case(self):
        result = fit_profiles(self.x, method="pam", representation="raw", k=3)
        distances = distance_matrix(self.x)
        optimum = min(float(distances[:, ids].min(axis=1).sum()) for ids in itertools.combinations(range(len(self.x)),3))
        self.assertAlmostEqual(result.diagnostics["cost"], optimum)
        self.assertEqual(adjusted_rand_index(result.labels,[0,0,1,1,2,2]),1)

    def test_all_methods_recover_hand_separated_profiles(self):
        for method in ("pam","kmeans","average_linkage"):
            for representation in ("raw","sqrt"):
                with self.subTest(method=method, representation=representation):
                    fit = fit_profiles(self.x, method=method, representation=representation, k=3, n_init=4)
                    self.assertEqual(adjusted_rand_index(fit.labels,[0,0,1,1,2,2]),1)
                    json.dumps(fit.to_dict(), allow_nan=False)

    def test_one_group_is_supported_without_a_significance_claim(self):
        fit = fit_profiles(self.x, k=1)
        self.assertEqual(fit.labels.tolist(),[0]*6)
        self.assertIsNone(fit.diagnostics["native_silhouette"])

    def test_ari_permutation_and_known_crossed_partition(self):
        self.assertEqual(adjusted_rand_index([0,0,1,1],[9,9,2,2]),1)
        self.assertAlmostEqual(adjusted_rand_index([0,0,1,1],[0,1,0,1]),-.5)
        self.assertEqual(adjusted_rand_index([],[]),1)
        with self.assertRaises(ValueError):
            adjusted_rand_index([0],[0,1])

    def test_silhouette_singletons_zero_and_undefined(self):
        d = np.array([[0,1,4],[1,0,3],[4,3,0]],float)
        self.assertAlmostEqual(silhouette(d,[0,0,1]),(.75+2/3)/3)
        self.assertIsNone(silhouette(d,[0,0,0]))
        self.assertIsNone(silhouette(d,[0,1,2]))

    def test_comparison_is_reproducible_and_retains_every_configuration(self):
        kwargs = dict(ks=(1,2),n_init=2,resamples=3,candidate_counts=[2,2,2,2,3,3],states=["S"]*3+["T"]*3)
        first = compare_profiles(self.x, **kwargs)
        second = compare_profiles(self.x, **kwargs)
        self.assertEqual(first,second)
        self.assertEqual(len(first["configurations"]),12)
        self.assertEqual(len(first["representation_comparisons"]),6)
        self.assertTrue(first["metadata"]["candidate_counts_observed"])
        json.dumps(first, allow_nan=False)

    def test_identical_profiles_are_explicitly_skipped_for_k_above_one(self):
        result = compare_profiles([[.6,.4]]*4, ks=(1,2),methods=("pam",),representations=("raw",))
        self.assertEqual(result["configurations"][1]["status"],"skipped")
        self.assertEqual(result["configurations"][0]["status"],"ok")


if __name__ == "__main__":
    unittest.main()
