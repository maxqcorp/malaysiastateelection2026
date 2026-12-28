"""Independent mathematical and input-contract checks.

These deliberately use hand calculations, exhaustive small cases, and a second
average-linkage implementation instead of copying the production calculations.
"""
from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    from scipy.cluster.hierarchy import linkage, cut_tree
    from scipy.spatial.distance import squareform
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    HAVE_REFERENCE_LIBRARIES = True
except ImportError:
    HAVE_REFERENCE_LIBRARIES = False

from electoral_profiles import (
    adjusted_rand_index,
    compare_profiles,
    distance_matrix,
    fit_profiles,
    from_candidate_csv,
    hellinger_distances,
    validate_ranked_shares,
)
from electoral_profiles import _algorithms


def direct_distances(points):
    points = np.asarray(points, dtype=float)
    return np.array([[np.linalg.norm(a - b) for b in points] for a in points])


def exhaustive_average_linkage(distances, k):
    """Independently recompute all original pair distances on every merge."""
    groups = [[i] for i in range(len(distances))]
    while len(groups) > k:
        choices = []
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                score = sum(distances[a, b] for a in groups[i] for b in groups[j])
                score /= len(groups[i]) * len(groups[j])
                choices.append((score, i, j))
        _, i, j = min(choices)
        combined = sorted(groups[i] + groups[j])
        groups = [g for p, g in enumerate(groups) if p not in (i, j)] + [combined]
    labels = np.empty(len(distances), dtype=int)
    for label, group in enumerate(groups):
        labels[group] = label
    return labels


class IndependentNumericalTests(unittest.TestCase):
    def test_nearby_profiles_do_not_lose_distance_to_cancellation(self):
        shares = np.array([[.5 + e, .5 - e]
                           for e in (1e-10, 2e-10, 3e-10, 4e-10)])
        expected = direct_distances(shares)
        np.testing.assert_allclose(distance_matrix(shares), expected,
                                   rtol=1e-12, atol=1e-25)
        result = fit_profiles(shares, method='pam', representation='raw', k=2)
        self.assertEqual(len(np.unique(result.labels)), 2)

    def test_hellinger_matches_direct_definition_including_zeros(self):
        shares = np.array([[.7, .3, 0], [.6, .25, .15], [1., 0, 0]])
        actual = hellinger_distances(shares)
        expected = np.array([[np.sqrt(np.sum((np.sqrt(a)-np.sqrt(b))**2)/2)
                              for b in shares] for a in shares])
        np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=2e-13)

    def test_ari_known_counterexample_and_label_renaming(self):
        self.assertAlmostEqual(adjusted_rand_index([0, 0, 1, 1], [0, 1, 0, 1]), -.5)
        self.assertAlmostEqual(adjusted_rand_index([1, 1, 4, 4], [7, 7, 2, 2]), 1.)

    def test_pam_exact_cost_and_local_optimum_on_small_cases(self):
        rng = np.random.default_rng(7901)
        for n, k in [(7, 2), (8, 3), (11, 4)]:
            points = rng.normal(size=(n, 3))
            distances = direct_distances(points)
            _, model = _algorithms.pam(distances, k)
            medoids = model['medoid_indices']
            actual_cost = sum(min(distances[i, m] for m in medoids) for i in range(n))
            self.assertAlmostEqual(model['cost'], actual_cost, places=11)
            for slot in range(k):
                for replacement in set(range(n)) - set(medoids):
                    alternate = medoids.copy()
                    alternate[slot] = replacement
                    alternate_cost = sum(min(distances[i, m] for m in alternate) for i in range(n))
                    self.assertGreaterEqual(alternate_cost - actual_cost, -1e-9)

    def test_pam_recovers_global_optimum_on_separated_hand_case(self):
        points = np.array([[0.], [.1], [.2], [4.], [4.1], [4.2]])
        distances = direct_distances(points)
        labels, model = _algorithms.pam(distances, 2)
        optimum = min(sum(min(distances[i, m] for m in medoids) for i in range(len(points)))
                      for medoids in itertools.combinations(range(len(points)), 2))
        self.assertAlmostEqual(model['cost'], optimum, places=12)
        self.assertAlmostEqual(adjusted_rand_index(labels, [0, 0, 0, 1, 1, 1]), 1.)

    def test_small_scale_does_not_change_separated_algorithm_solutions(self):
        points = np.array([[0., 0.], [.1, 0.], [0., .1],
                           [4., 4.], [4.1, 4.], [4., 4.1]])
        expected = [0, 0, 0, 1, 1, 1]
        for scale in (1e-10, 1., 1e5):
            labels, _ = _algorithms.pam(direct_distances(scale*points), 2)
            self.assertAlmostEqual(adjusted_rand_index(labels, expected), 1.)
            labels, _ = _algorithms.kmeans(scale*points, 2, seed=439, n_init=10)
            self.assertAlmostEqual(adjusted_rand_index(labels, expected), 1.)

    def test_kmeans_final_assignments_satisfy_nearest_centroid_condition(self):
        rng = np.random.default_rng(9493)
        for m in (2, 3, 4, 5):
            for _ in range(5):
                shares = np.sort(rng.dirichlet(np.ones(m), size=25), axis=1)[:, ::-1]
                result = fit_profiles(shares, method='kmeans', representation='sqrt',
                                      k=3, seed=103, n_init=10)
                features = np.sqrt(shares)
                centers = np.array([features[result.labels == c].mean(axis=0)
                                    for c in range(3)])
                for feature, assigned in zip(features, result.labels):
                    costs = np.sum((centers-feature)**2, axis=1)
                    self.assertLessEqual(costs[assigned], costs.min() + 1e-13)

    def test_average_linkage_matches_independent_recomputation(self):
        rng = np.random.default_rng(1930)
        for n in (8, 13):
            distances = direct_distances(rng.normal(size=(n, 4)))
            actual = _algorithms.average_linkage(distances, (2, 3, 4))
            for k in (2, 3, 4):
                expected = exhaustive_average_linkage(distances, k)
                self.assertAlmostEqual(adjusted_rand_index(actual[k], expected), 1.)

    def test_public_fit_is_repeatable_and_preserves_input(self):
        shares = np.array([[.91, .09, 0], [.88, .12, 0], [.61, .39, 0],
                           [.59, .41, 0], [.40, .35, .25], [.39, .36, .25]])
        original = shares.copy()
        for method in ('pam', 'kmeans', 'average_linkage'):
            first = fit_profiles(shares, method=method, representation='sqrt', k=3, seed=781)
            second = fit_profiles(shares, method=method, representation='sqrt', k=3, seed=781)
            np.testing.assert_array_equal(first.labels, second.labels)
            np.testing.assert_array_equal(shares, original)
            json.dumps(first.to_dict(), allow_nan=False)

    def test_rejects_impossible_ranked_compositions(self):
        for shares in ([[.4, .6]], [[.8, -.2, .4]], [[.6, .3]],
                       [[float('nan'), 0]], [[float('inf'), 0]]):
            with self.subTest(shares=shares):
                with self.assertRaises(ValueError):
                    validate_ranked_shares(shares)


class IndependentInputContractTests(unittest.TestCase):
    def load_text(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.csv'
            path.write_text(text, encoding='utf-8')
            return from_candidate_csv(path)

    def test_zero_vote_contestant_is_not_erased_as_absent(self):
        dataset = self.load_text('contest_id,candidate,votes,state\n'
                                 'C1,A,10,East\nC1,B,0,East\n'
                                 'C2,C,9,West\nC2,D,1,West\nC2,E,0,West\n')
        np.testing.assert_array_equal(dataset.candidate_counts, [2, 3])
        self.assertEqual(dataset.shares.shape, (2, 3))
        np.testing.assert_allclose(dataset.shares, [[1., 0., 0.], [.9, .1, 0.]])

    def test_csv_rejects_nonfinite_negative_fractional_or_missing_votes(self):
        for value in ('NaN', 'inf', '-1', '1.5', ''):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.load_text('contest_id,candidate,votes\nC1,A,10\nC1,B,' + value + '\n')

    def test_csv_rejects_duplicate_candidate(self):
        with self.assertRaises(ValueError):
            self.load_text('contest_id,candidate,votes\nC1,A,10\nC1,A,3\n')

    def test_csv_rejects_ambiguous_headers_and_extra_fields(self):
        for text in ('contest_id,candidate,votes,votes\nC1,A,10,100\nC1,B,3,30\n',
                     'contest_id,candidate,votes\nC1,A,10,EXTRA\nC1,B,3\n'):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    self.load_text(text)

    def test_csv_rejects_conflicting_state_and_zero_total(self):
        for text in ('contest_id,candidate,votes,state\nC1,A,10,East\nC1,B,3,West\n',
                     'contest_id,candidate,votes\nC1,A,0\nC1,B,0\n'):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    self.load_text(text)


@unittest.skipUnless(HAVE_REFERENCE_LIBRARIES,
                     'Optional independent SciPy/scikit-learn cross-checks')
class IndependentReferenceLibraryTests(unittest.TestCase):
    def test_ari_matches_scikit_learn_on_random_labelings(self):
        rng = np.random.default_rng(481)
        for _ in range(50):
            first = rng.integers(0, 5, 31)
            second = rng.integers(0, 7, 31)
            self.assertAlmostEqual(adjusted_rand_index(first, second),
                                   adjusted_rand_score(first, second), places=13)

    def test_average_linkage_matches_scipy_on_untied_cases(self):
        rng = np.random.default_rng(939)
        for _ in range(10):
            distances = direct_distances(rng.normal(size=(19, 4)))
            reference_tree = linkage(squareform(distances), method='average')
            actual = _algorithms.average_linkage(distances, (2, 3, 4))
            for k in (2, 3, 4):
                reference = cut_tree(reference_tree, n_clusters=[k]).ravel()
                self.assertAlmostEqual(adjusted_rand_index(actual[k], reference), 1.)

    def test_silhouette_matches_scikit_learn_including_singleton(self):
        rng = np.random.default_rng(941)
        for _ in range(20):
            distances = direct_distances(rng.normal(size=(13, 4)))
            labels = np.array([0]*5 + [1]*7 + [2])
            self.assertAlmostEqual(_algorithms.silhouette(distances, labels),
                                   silhouette_score(distances, labels, metric='precomputed'), places=12)


if __name__ == '__main__':
    unittest.main()
