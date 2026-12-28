"""Validated, dataset-independent interfaces to established clustering methods.

Rows describe complete contests in descending vote-share order. Zero padding
does not create hypothetical candidates. A contestant receiving zero votes
still counts as a contestant; pass candidate_counts to retain that distinction.
"""
from __future__ import annotations

import csv
import hashlib
import math
import platform
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import _algorithms as alg

METHODS = ("pam", "kmeans", "average_linkage")
REPRESENTATIONS = ("raw", "sqrt")


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    try:
        result = int(value)
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be an integer >= {minimum}") from None
    if not math.isfinite(numeric) or numeric != result or result < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return result


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_json_value(x) for x in value.tolist()]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@dataclass
class Dataset:
    """Validated contest rows and observed contestant counts, including zero votes."""

    ids: List[str]
    states: List[str]
    shares: np.ndarray
    candidate_counts: np.ndarray
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return _json_value(vars(self))


@dataclass
class FitResult:
    """A partition and diagnostics, without a claim of true political membership."""

    labels: np.ndarray
    diagnostics: Dict[str, Any]
    parameters: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return _json_value(vars(self))


def validate_ranked_shares(shares: Any, candidate_counts: Optional[Any] = None) -> np.ndarray:
    """Return a copy of finite, descending, nonnegative, unit-sum profiles.

    No normalization, sorting, clipping, or pseudocount is silently applied.
    Explicit candidate_counts may exceed the number of positive shares, because
    a registered contestant can receive zero votes. Entries beyond the observed
    candidate count must be zero. Without counts, this distinction is unknown.
    """
    try:
        x = np.array(shares, dtype=float, copy=True)
    except (TypeError, ValueError):
        raise ValueError("shares must be a numeric two-dimensional matrix") from None
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError("shares must be a nonempty two-dimensional matrix")
    if not np.all(np.isfinite(x)) or np.any(x < 0):
        raise ValueError("shares must be finite and nonnegative")
    if not np.allclose(x.sum(axis=1), 1.0, rtol=0, atol=1e-9):
        raise ValueError("each share row must sum to one (use proportions, not percentages)")
    if np.any(np.diff(x, axis=1) > 1e-12):
        raise ValueError("each share row must be ranked in descending order")
    if candidate_counts is not None:
        raw_counts = np.asarray(candidate_counts)
        if raw_counts.ndim != 1 or len(raw_counts) != len(x):
            raise ValueError("candidate_counts must have one value per profile")
        for i, value in enumerate(raw_counts):
            count = _integer(value, "candidate count", 1)
            if count > x.shape[1]:
                raise ValueError("candidate count cannot exceed the number of share columns")
            if np.any(x[i, count:] != 0):
                raise ValueError("shares beyond the observed candidate count must be zero")
    return x


def from_candidate_csv(path: Any) -> Dataset:
    """Read candidate-level CSV: contest_id,candidate,votes[,state].

    Rows retain first-seen contest order. Candidate votes must be nonnegative
    integers and each contest must have positive total votes. Contest identifiers
    must uniquely identify elections as well as constituencies. Missing rows
    cannot be detected from this minimal schema; source completeness is a
    separate research audit.
    """
    source = Path(path)
    contents = source.read_bytes()
    contests: Dict[str, Dict[str, Any]] = OrderedDict()
    with source.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("CSV must contain a header with unique column names")
        required = {"contest_id", "candidate", "votes"}
        if not required.issubset(reader.fieldnames):
            raise ValueError("CSV requires columns: contest_id, candidate, votes")
        total_rows = 0
        for line_number, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"ragged CSV row at line {line_number}")
            identifier = row["contest_id"].strip()
            candidate = row["candidate"].strip()
            state = row.get("state", "").strip()
            if not identifier or not candidate:
                raise ValueError(f"contest_id and candidate must be nonempty at line {line_number}")
            votes_text = row["votes"].strip()
            if not votes_text or not votes_text.isdecimal():
                raise ValueError(f"votes must be a nonnegative integer at line {line_number}")
            votes = int(votes_text)
            if votes > np.iinfo(np.int64).max:
                raise ValueError(f"vote value too large at line {line_number}")
            contest = contests.setdefault(identifier, {"state": state, "candidates": set(), "votes": []})
            if contest["state"] != state:
                raise ValueError(f"inconsistent state for contest {identifier}")
            if candidate in contest["candidates"]:
                raise ValueError(f"duplicate candidate {candidate!r} in contest {identifier}")
            contest["candidates"].add(candidate)
            contest["votes"].append(votes)
            total_rows += 1
    if not contests:
        raise ValueError("CSV contains no candidate records")
    dimension = max(len(c["votes"]) for c in contests.values())
    profiles = np.zeros((len(contests), dimension))
    candidate_counts = np.empty(len(contests), dtype=int)
    for i, (identifier, contest) in enumerate(contests.items()):
        total = sum(contest["votes"])
        if total <= 0:
            raise ValueError(f"contest {identifier} has no positive votes")
        if total > np.iinfo(np.int64).max:
            raise ValueError(f"vote total too large for contest {identifier}")
        count = len(contest["votes"])
        candidate_counts[i] = count
        profiles[i, :count] = np.array(sorted(contest["votes"], reverse=True), dtype=float) / total
    validate_ranked_shares(profiles, candidate_counts)
    return Dataset(
        ids=list(contests), states=[c["state"] for c in contests.values()],
        shares=profiles, candidate_counts=candidate_counts,
        metadata={"source_sha256": hashlib.sha256(contents).hexdigest(),
                  "candidate_records": total_rows, "contests": len(contests),
                  "share_dimension": dimension, "candidate_counts_observed": True,
                  "source_completeness_verified": False,
                  "interpretation": "ranked candidate vote shares; party and candidate identities do not enter distances"},
    )


def distance_matrix(x: Any) -> np.ndarray:
    """Compute Euclidean pairwise distances for a finite feature matrix."""
    matrix = np.asarray(x, dtype=float)
    if matrix.ndim != 2 or len(matrix) < 1 or not np.all(np.isfinite(matrix)):
        raise ValueError("distance input must be a nonempty finite matrix")
    return alg.distance_matrix(matrix)


def hellinger_distances(shares: Any) -> np.ndarray:
    """Hellinger distance, sqrt(sum((sqrt(p)-sqrt(q))**2)/2)."""
    return alg.hellinger_matrix(validate_ranked_shares(shares))


def adjusted_rand_index(a: Any, b: Any) -> float:
    """Label-permutation-invariant agreement of two equal-length partitions."""
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b):
        raise ValueError("partitions must be equal-length one-dimensional arrays")
    if len(a) == 0:
        return 1.0
    return alg.adjusted_rand(a, b)


def silhouette(distances: Any, labels: Any) -> Optional[float]:
    """Mean silhouette from a precomputed distance matrix; None if undefined."""
    d, groups = np.asarray(distances, dtype=float), np.asarray(labels)
    if groups.ndim != 1 or d.shape != (len(groups), len(groups)) or len(groups) == 0:
        raise ValueError("distances must be square and match nonempty labels")
    if not np.all(np.isfinite(d)) or np.any(d < -1e-12):
        raise ValueError("distances must be finite and nonnegative")
    if not np.allclose(d, d.T, rtol=0, atol=1e-10) or not np.allclose(np.diag(d), 0, rtol=0, atol=1e-10):
        raise ValueError("distance matrix must be symmetric with zero diagonal")
    result = alg.silhouette(d, groups)
    return float(result) if math.isfinite(result) else None


def fit_profiles(shares: Any, method: str = "pam", representation: str = "sqrt",
                 k: int = 3, seed: int = 42, n_init: int = 10) -> FitResult:
    """Fit an established clustering method to a validated ranked composition.

    k=1 represents a one-group partition without claiming a formal no-cluster
    conclusion. Square-root Euclidean geometry is proportional to Hellinger.
    Native and common Hellinger silhouettes are diagnostics, not criteria that
    establish a politically true representation or number of clusters.
    """
    x = validate_ranked_shares(shares)
    k = _integer(k, "k", 1)
    seed = _integer(seed, "seed")
    n_init = _integer(n_init, "n_init", 1)
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if representation not in REPRESENTATIONS:
        raise ValueError(f"representation must be one of {REPRESENTATIONS}")
    if k > len(x) or (k != 1 and k >= len(x)):
        raise ValueError("k must be one or satisfy 2 <= k < number of profiles")
    if len(np.unique(x, axis=0)) < k:
        raise ValueError("clustering requires at least k distinct profiles")
    transformed = x if representation == "raw" else np.sqrt(x)
    distances = distance_matrix(transformed)
    if k == 1:
        labels, model = np.zeros(len(x), dtype=int), {"one_group_partition": True}
    elif method == "pam":
        labels, model = alg.pam(distances, k)
    elif method == "kmeans":
        labels, model = alg.kmeans(transformed, k, seed, n_init=n_init)
    else:
        labels, model = alg.average_linkage(distances, ks=(k,))[k], {"linkage": "average"}
    diagnostics = {**model,
                   "native_silhouette": silhouette(distances, labels),
                   "hellinger_silhouette": silhouette(hellinger_distances(x), labels),
                   "cluster_sizes": {str(c): int(np.sum(labels == c)) for c in np.unique(labels)}}
    parameters = {"method": method, "representation": representation, "k": k,
                  "seed": seed, "n_init": n_init,
                  "geometry": "euclidean" if representation == "raw" else "square-root euclidean (proportional to Hellinger)"}
    return FitResult(labels, _json_value(diagnostics), parameters)


def _subsample_indices(n: int, states: Optional[Any], rng: Any) -> np.ndarray:
    if states is None:
        return np.sort(rng.choice(n, size=max(1, int(math.floor(.8 * n))), replace=False))
    state_array = np.asarray(states, dtype=str)
    chosen = []
    for state in np.unique(state_array):
        positions = np.flatnonzero(state_array == state)
        take = max(1, int(math.floor(.8 * len(positions))))
        chosen.extend(rng.choice(positions, size=take, replace=False).tolist())
    return np.array(sorted(chosen), dtype=int)


def compare_profiles(shares: Any, ks: Any = (2, 3), methods: Any = METHODS,
                     representations: Any = REPRESENTATIONS, seed: int = 42,
                     n_init: int = 10, resamples: int = 0,
                     candidate_counts: Optional[Any] = None,
                     states: Optional[Any] = None) -> Dict[str, Any]:
    """Compare declared configurations without automatically selecting a winner.

    Optional 80% subsampling measures agreement with the full-data partition on
    shared observations. It is an analytic reproducibility diagnostic, not a
    confidence interval or probability of true political membership. States,
    when supplied, stratify subsampling and never enter clustering features.
    """
    from . import __version__
    x = validate_ranked_shares(shares, candidate_counts)
    seed, n_init = _integer(seed, "seed"), _integer(n_init, "n_init", 1)
    resamples = _integer(resamples, "resamples")
    ks = tuple(_integer(k, "k", 1) for k in ks)
    methods, representations = tuple(methods), tuple(representations)
    if not ks or not methods or not representations:
        raise ValueError("ks, methods and representations must be nonempty")
    if len(set(ks)) != len(ks) or len(set(methods)) != len(methods) or len(set(representations)) != len(representations):
        raise ValueError("configuration lists must not contain duplicates")
    if any(k > len(x) or (k != 1 and k >= len(x)) for k in ks):
        raise ValueError("each k must be one or satisfy 2 <= k < number of profiles")
    if any(m not in METHODS for m in methods) or any(r not in REPRESENTATIONS for r in representations):
        raise ValueError("unsupported method or representation")
    if states is not None and (np.asarray(states).ndim != 1 or len(states) != len(x)):
        raise ValueError("states must have one value per profile")
    observed_counts = None if candidate_counts is None else np.asarray(candidate_counts, dtype=int)
    rng = np.random.default_rng(seed)
    subsamples = [_subsample_indices(len(x), states, rng) for _ in range(resamples)]
    configurations = []
    partitions = {}
    for rep in representations:
        for method in methods:
            for k in ks:
                key = f"{rep}__{method}__k{k}"
                if len(np.unique(x, axis=0)) < k:
                    configurations.append({"id": key, "representation": rep, "method": method,
                                           "k": k, "status": "skipped", "reason": "fewer than k distinct profiles",
                                           "labels": None, "native_silhouette": None,
                                           "hellinger_silhouette": None, "candidate_count_ari": None,
                                           "stability": None, "diagnostics": {}})
                    continue
                fit = fit_profiles(x, method=method, representation=rep, k=k, seed=seed, n_init=n_init)
                partitions[(rep, method, k)] = fit.labels
                agreements, skipped = [], 0
                for index, ids in enumerate(subsamples):
                    if (k != 1 and len(ids) <= k) or len(np.unique(x[ids], axis=0)) < k:
                        skipped += 1
                        continue
                    alternative = fit_profiles(x[ids], method=method, representation=rep, k=k,
                                               seed=seed + index + 1, n_init=n_init)
                    agreements.append(adjusted_rand_index(fit.labels[ids], alternative.labels))
                stability = None
                if resamples:
                    stability = {"requested": resamples, "completed": len(agreements), "skipped": skipped,
                                 "reference_ari_median": float(np.median(agreements)) if agreements else None,
                                 "reference_ari_minimum": min(agreements) if agreements else None,
                                 "reference_aris": agreements,
                                 "interpretation": "agreement under 80% subsampling, not membership probabilities"}
                configurations.append({"id": key, **fit.parameters, "status": "ok", "labels": fit.labels.tolist(),
                                       "native_silhouette": fit.diagnostics["native_silhouette"],
                                       "hellinger_silhouette": fit.diagnostics["hellinger_silhouette"],
                                       "candidate_count_ari": adjusted_rand_index(fit.labels, observed_counts) if observed_counts is not None else None,
                                       "stability": stability, "diagnostics": fit.diagnostics})
    comparisons = []
    if "raw" in representations and "sqrt" in representations:
        for method in methods:
            for k in ks:
                if ("raw", method, k) in partitions and ("sqrt", method, k) in partitions:
                    comparisons.append({"method": method, "k": k, "representation_a": "raw",
                                        "representation_b": "sqrt", "ari": adjusted_rand_index(
                                            partitions[("raw", method, k)], partitions[("sqrt", method, k)])})
    digest = hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()
    metadata = {"package_version": __version__, "seed": seed, "n_init": n_init,
                "n_profiles": len(x), "dimension": x.shape[1], "profile_sha256": digest,
                "candidate_counts_observed": candidate_counts is not None,
                "resamples": resamples, "subsample_fraction": .8,
                "state_stratified_subsampling": states is not None,
                "python_version": platform.python_version(), "numpy_version": np.__version__,
                "limitations": ["Established algorithms; no algorithmic novelty is claimed.",
                                "No representation or cluster count is selected as politically true.",
                                "Silhouette is geometry-dependent; the common Hellinger score is not geometry-free.",
                                "Resampling stability is not evidence of population cluster existence.",
                                "Candidate-count agreement is descriptive, not a significance test.",
                                "No source verification or nationwide generalisability is established by this toolkit."]}
    return _json_value({"configurations": configurations, "representation_comparisons": comparisons, "metadata": metadata})
