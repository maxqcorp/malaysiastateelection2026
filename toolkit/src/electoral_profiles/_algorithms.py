"""Established small-sample algorithms extracted from the exploratory study.

These are NumPy implementations of established methods, not novel algorithms.
Input validation and public interfaces live in core.py.
"""
from __future__ import annotations
import math
import numpy as np

def distance_matrix(x):
    x = np.asarray(x, dtype=float)
    # The norm-expansion identity loses close-profile differences through
    # cancellation. Accumulate coordinate differences with O(n**2) storage.
    sq = np.zeros((len(x), len(x)), dtype=float)
    for coordinate in range(x.shape[1]):
        delta = x[:, coordinate, None] - x[None, :, coordinate]
        sq += delta * delta
    d = np.sqrt(sq)
    np.fill_diagonal(d, 0.0)
    return d


def hellinger_matrix(shares):
    return distance_matrix(np.sqrt(shares)) / math.sqrt(2)


def canonical_labels(labels):
    """Order labels by the first input object in each cluster."""
    labels = np.asarray(labels, dtype=int)
    mapping = {old: new for new, old in enumerate(sorted(np.unique(labels), key=lambda c: int(np.flatnonzero(labels == c)[0])))}
    return np.array([mapping[int(c)] for c in labels], dtype=int)


def kmeans(x, k, seed, n_init=30, max_iter=300):
    """K-means++ initialization, Lloyd updates and deterministic best SSE tie rule."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if not 1 < k <= n or len(np.unique(x, axis=0)) < k:
        raise ValueError("K-means requires at least k distinct observations")
    best = None
    seeds = np.random.SeedSequence(seed).spawn(n_init)
    for ss in seeds:
        rng = np.random.default_rng(ss)
        chosen = [int(rng.integers(n))]
        min_sq = np.sum((x - x[chosen[0]]) ** 2, axis=1)
        while len(chosen) < k:
            weights = min_sq.copy()
            weights[chosen] = 0
            pick = int(rng.choice(n, p=weights / weights.sum())) if weights.sum() > 0 else next(i for i in range(n) if i not in chosen)
            chosen.append(pick)
            min_sq = np.minimum(min_sq, np.sum((x - x[pick]) ** 2, axis=1))
        centers = x[chosen].copy()
        labels = np.full(n, -1, dtype=int)
        for iteration in range(max_iter):
            ds = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(ds, axis=1)
            # Empty clusters: relocate distinct highest-error objects from donors
            # with at least two members. This guarantees k nonempty groups.
            sizes = np.bincount(new_labels, minlength=k)
            for empty in np.flatnonzero(sizes == 0):
                err = ds[np.arange(n), new_labels].copy()
                err[sizes[new_labels] < 2] = -np.inf
                pick = int(np.argmax(err))
                sizes[new_labels[pick]] -= 1
                new_labels[pick] = int(empty)
                sizes[empty] += 1
            new_centers = np.array([x[new_labels == c].mean(axis=0) for c in range(k)])
            converged = np.array_equal(labels, new_labels)
            labels, centers = new_labels, new_centers
            if converged:
                break
        sse = float(np.sum((x - centers[labels]) ** 2))
        labels = canonical_labels(labels)
        signature = tuple(labels.tolist())
        tolerance = 0.0 if best is None else 32 * np.finfo(float).eps * max(abs(sse), abs(best[0]), np.finfo(float).tiny)
        if best is None or sse < best[0] - tolerance or (abs(sse - best[0]) <= tolerance and signature < best[1]):
            best = (sse, signature, labels, iteration + 1)
    return best[2], {"sse": best[0], "iterations": best[3], "n_init": n_init}


def pam_swap_delta(d, medoids):
    """Exact cost changes for all medoid/nonmedoid swaps, vectorized by point."""
    medoids = np.asarray(medoids, dtype=int)
    dm = d[:, medoids]
    own = np.argmin(dm, axis=1)
    sorted_dm = np.sort(dm, axis=1)
    near, second = sorted_dm[:, 0], sorted_dm[:, 1]
    base = np.minimum(d - near[:, None], 0).sum(axis=0)
    deltas = np.empty((len(medoids), len(d)))
    for j in range(len(medoids)):
        mask = own == j
        correction = (np.minimum(d[mask], second[mask, None]) - np.minimum(d[mask], near[mask, None])).sum(axis=0)
        deltas[j] = base + correction
    deltas[:, medoids] = np.inf
    return deltas


def pam(d, k, max_iter=200):
    """Deterministic PAM BUILD followed by exhaustive best-improving SWAP."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    if not 1 < k < n:
        raise ValueError("PAM requires 1 < k < n")
    medoids = [int(np.argmin(d.sum(axis=0)))]
    nearest = d[:, medoids[0]].copy()
    while len(medoids) < k:
        gain = np.maximum(nearest[:, None] - d, 0).sum(axis=0)
        gain[medoids] = -np.inf
        candidate = int(np.argmax(gain))
        medoids.append(candidate)
        nearest = np.minimum(nearest, d[:, candidate])
    for iteration in range(max_iter):
        deltas = pam_swap_delta(d, medoids)
        pos = np.unravel_index(int(np.argmin(deltas)), deltas.shape)
        current_cost = float(np.min(d[:, medoids], axis=1).sum())
        tolerance = 32 * np.finfo(float).eps * max(current_cost, np.finfo(float).tiny)
        if float(deltas[pos]) >= -tolerance:
            break
        medoids[pos[0]] = int(pos[1])
    else:
        raise RuntimeError("PAM SWAP did not converge")
    medoids.sort()
    original_labels = np.argmin(d[:, medoids], axis=1)
    if len(np.unique(original_labels)) != k:
        raise RuntimeError("PAM produced empty groups")
    labels = canonical_labels(original_labels)
    aligned_medoids = {str(int(labels[np.flatnonzero(original_labels == old)[0]])): int(medoid) for old, medoid in enumerate(medoids)}
    return labels, {"cost": float(np.min(d[:, medoids], axis=1).sum()), "medoid_indices": medoids, "cluster_to_medoid_index_0_based": aligned_medoids, "iterations": iteration + 1}


def average_linkage(d, ks=(2, 3)):
    """UPGMA/Lance-Williams weighted update; deterministic tied-pair order."""
    d = np.array(d, dtype=float, copy=True)
    n = len(d)
    np.fill_diagonal(d, np.inf)
    groups = {i: [i] for i in range(n)}
    snapshots = {}
    while len(groups) >= min(ks):
        if len(groups) in ks:
            labels = np.empty(n, dtype=int)
            ordered = sorted(groups.values(), key=min)
            for label, ids in enumerate(ordered):
                labels[ids] = label
            snapshots[len(groups)] = labels
        if len(groups) == min(ks):
            break
        a, b = np.unravel_index(int(np.argmin(d)), d.shape)
        if a > b:
            a, b = b, a
        na, nb = len(groups[a]), len(groups[b])
        active = [j for j in groups if j not in (a, b)]
        updated = (na * d[a, active] + nb * d[b, active]) / (na + nb)
        d[a, active] = updated
        d[active, a] = updated
        d[b, :] = np.inf
        d[:, b] = np.inf
        d[a, a] = np.inf
        groups[a] += groups.pop(b)
    return snapshots


def adjusted_rand(a, b):
    a, b = np.asarray(a), np.asarray(b)
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((ai.max() + 1, bi.max() + 1), dtype=np.int64)
    np.add.at(table, (ai, bi), 1)
    pairs = lambda x: np.sum(x * (x - 1) / 2)
    n_pairs = len(a) * (len(a) - 1) / 2
    if n_pairs == 0:
        return 1.0
    nij = pairs(table)
    row, col = pairs(table.sum(axis=1)), pairs(table.sum(axis=0))
    expected = row * col / n_pairs
    denominator = (row + col) / 2 - expected
    return float((nij - expected) / denominator) if abs(denominator) > 1e-14 else 1.0


def silhouette(d, labels):
    labels = np.asarray(labels)
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= len(labels):
        return float("nan")
    scores = np.zeros(len(labels))
    for i in range(len(labels)):
        own = labels == labels[i]
        if own.sum() == 1:
            continue
        a = float(d[i, own].sum() / (own.sum() - 1))
        b = min(float(d[i, labels == c].mean()) for c in unique if c != labels[i])
        scores[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0
    return float(scores.mean())
