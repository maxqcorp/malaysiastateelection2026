"""Run a small comparison using only the supplied synthetic data."""
from pathlib import Path

from electoral_profiles import compare_profiles, from_candidate_csv


data = from_candidate_csv(Path(__file__).with_name("synthetic_candidates.csv"))
results = compare_profiles(
    data.shares, ks=(2, 3), seed=42, n_init=10, resamples=5,
    candidate_counts=data.candidate_counts, states=data.states,
)
for row in results["representation_comparisons"]:
    print(row)
