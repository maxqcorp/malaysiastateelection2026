"""Reusable electoral composition diagnostics with explicit interpretation limits."""

__version__ = "0.1.0"

from .core import (
    Dataset,
    FitResult,
    adjusted_rand_index,
    compare_profiles,
    distance_matrix,
    fit_profiles,
    from_candidate_csv,
    hellinger_distances,
    silhouette,
    validate_ranked_shares,
)

__all__ = [
    "Dataset", "FitResult", "adjusted_rand_index", "compare_profiles",
    "distance_matrix", "fit_profiles", "from_candidate_csv",
    "hellinger_distances", "silhouette", "validate_ranked_shares", "__version__",
]
