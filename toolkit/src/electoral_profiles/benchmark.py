"""Controlled composition generators and a bounded validation-protocol pilot.

This module is research software. Its Monte Carlo tail probability refers only
to an explicitly specified generative reference; it is not a probability that
an electoral typology is politically true, nor a universal cluster test.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import numbers
import platform
import time
from pathlib import Path

import numpy as np

from . import adjusted_rand_index, fit_profiles


_CENTRES = {
    2: ([.85, .15], [.54, .46]),
    3: ([.80, .12, .08], [.40, .33, .27]),
    4: ([.72, .14, .09, .05], [.32, .27, .23, .18]),
    5: ([.68, .14, .09, .06, .03], [.28, .23, .19, .16, .14]),
}
_SCENARIOS = {
    "continuous_dirichlet", "continuous_logistic_normal", "separated",
    "overlapping", "imbalanced",
}


# Bundled fallback keeps the installed wheel independent of the repository tree.
_BUNDLED_CONFIG = json.loads(r'''{
  "schema_version": 1,
  "name": "ranked-electoral-composition-validation-pilot",
  "status": "bounded research pilot; not a validated general cluster-existence test",
  "n": 48,
  "repeats": 5,
  "method": "pam",
  "representations": [
    "raw",
    "sqrt"
  ],
  "ks": [
    2,
    3,
    4
  ],
  "n_init": 10,
  "reference_replicates": 39,
  "stability_resamples": 5,
  "subsample_fraction": 0.8,
  "alpha": 0.05,
  "agreement_threshold": 0.8,
  "stability_threshold": 0.8,
  "score_threshold": 0.35,
  "development_seed": 1729,
  "calibration_seed": 104729,
  "evaluation_seed": 20261123,
  "reference_model": "symmetric Dirichlet(alpha=2), sorted descending within observed candidate support",
  "reference_concentration_per_component": 2.0,
  "search_statistic": "maximum common Hellinger silhouette over both representations and all candidate k",
  "rep_selection": "maximum common Hellinger silhouette within each representation, smallest k breaks score ties",
  "monte_carlo_tail": "(1 + number of reference search statistics >= observed)/(B+1)",
  "stability_definition": "median ARI against full-data labels on shared observations across paired 80% subsamples; candidate-count stratified when variable",
  "planted_profiles": {
    "2": {
      "dominant": [
        0.85,
        0.15
      ],
      "diffuse": [
        0.54,
        0.46
      ]
    },
    "3": {
      "dominant": [
        0.8,
        0.12,
        0.08
      ],
      "diffuse": [
        0.4,
        0.33,
        0.27
      ]
    },
    "4": {
      "dominant": [
        0.72,
        0.14,
        0.09,
        0.05
      ],
      "diffuse": [
        0.32,
        0.27,
        0.23,
        0.18
      ]
    },
    "5": {
      "dominant": [
        0.68,
        0.14,
        0.09,
        0.06,
        0.03
      ],
      "diffuse": [
        0.28,
        0.23,
        0.19,
        0.16,
        0.14
      ]
    }
  },
  "separated_total_concentration": 500.0,
  "overlapping_total_concentration": 40.0,
  "overlap_interpolation": [
    0.4,
    0.6
  ],
  "imbalance_fraction": 0.85,
  "logistic_normal_sd": 0.8,
  "cases": [
    {
      "case": "continuous_m3",
      "scenario": "continuous_dirichlet",
      "candidate_count": 3,
      "planted": false
    },
    {
      "case": "alternative_continuous_m3",
      "scenario": "continuous_logistic_normal",
      "candidate_count": 3,
      "planted": false
    },
    {
      "case": "separated_m3",
      "scenario": "separated",
      "candidate_count": 3,
      "planted": true
    },
    {
      "case": "overlapping_m3",
      "scenario": "overlapping",
      "candidate_count": 3,
      "planted": true
    },
    {
      "case": "imbalanced_m3",
      "scenario": "imbalanced",
      "candidate_count": 3,
      "planted": true
    },
    {
      "case": "separated_m2",
      "scenario": "separated",
      "candidate_count": 2,
      "planted": true
    },
    {
      "case": "separated_m4",
      "scenario": "separated",
      "candidate_count": 4,
      "planted": true
    },
    {
      "case": "separated_m5",
      "scenario": "separated",
      "candidate_count": 5,
      "planted": true
    },
    {
      "case": "variable_support_continuum",
      "scenario": "continuous_dirichlet",
      "candidate_count": "variable",
      "planted": false
    }
  ],
  "baselines": [
    "score_screen",
    "stability_screen",
    "reference_screen",
    "joint_protocol"
  ],
  "interpretation_limits": [
    "Finite simulations support only the stated generators and parameters.",
    "Reference compatibility does not establish political truth or universal absence of clusters.",
    "Alternative continuous distributions may violate the chosen calibration reference.",
    "Variable support introduces genuine structural strata; no universal false-positive interpretation is assigned.",
    "Five evaluation replicates per case are a small pilot, not precise error-rate estimation.",
    "The common reference geometry and fixed thresholds are declared choices, not empirically established optima."
  ]
}''')


def _seed(parent: int, *keys: int) -> int:
    return int(np.random.SeedSequence([int(parent), *map(int, keys)])
               .generate_state(1, dtype=np.uint32)[0])


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _candidate_counts(n, candidate_count, rng):
    if isinstance(candidate_count, str):
        if candidate_count != "variable":
            raise ValueError("candidate_count must be 2, 3, 4, 5 or 'variable'")
        # Balanced fixed histogram; the row permutation varies by dataset.
        return rng.permutation(np.resize(np.arange(2, 6), n))
    if not isinstance(candidate_count, (int, np.integer)) or candidate_count not in _CENTRES:
        raise ValueError("candidate_count must be 2, 3, 4, 5 or 'variable'")
    return np.full(n, int(candidate_count), dtype=int)


def generate_profiles(scenario, n=80, seed=42, candidate_count=3,
                      separation=1.0, imbalance=.85):
    """Return ``(ranked_shares, candidate_counts, planted_labels_or_None)``.

    Positive shares are sorted inside the observed support and absent candidate
    positions are exactly zero. Continuous scenarios have no planted labels;
    this alone does not guarantee an absence of geometrical cluster structure.
    ``separation`` is in [0, 1] and controls two planted mean profiles. The
    overlapping scenario uses one fifth of that separation. No observed vote
    counts or uncertainty in recorded votes are simulated by this function.
    """
    if scenario not in _SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")
    if not isinstance(n, (int, np.integer)) or n < 8:
        raise ValueError("n must be an integer >= 8")
    if not 0 <= separation <= 1:
        raise ValueError("separation must be in [0, 1]")
    if not 0 < imbalance < 1:
        raise ValueError("imbalance must be in (0, 1)")
    rng = np.random.default_rng(seed)
    counts = _candidate_counts(int(n), candidate_count, rng)
    shares = np.zeros((n, int(counts.max())), dtype=float)
    planted = scenario in {"separated", "overlapping", "imbalanced"}
    labels = None
    if planted:
        fraction = imbalance if scenario == "imbalanced" else .5
        n0 = min(n - 1, max(1, int(np.floor(n * fraction))))
        labels = rng.permutation(np.r_[np.zeros(n0, dtype=int),
                                       np.ones(n - n0, dtype=int)])
    for i, m in enumerate(counts):
        if scenario == "continuous_dirichlet":
            p = rng.dirichlet(np.full(m, 2.0))
        elif scenario == "continuous_logistic_normal":
            logits = rng.normal(0.0, .8, m)
            p = np.exp(logits - logits.max())
            p /= p.sum()
        else:
            dominant, diffuse = map(np.asarray, _CENTRES[int(m)])
            effective_separation = separation * (.2 if scenario == "overlapping" else 1)
            t = (1 - effective_separation) / 2 + effective_separation * labels[i]
            centre = (1 - t) * dominant + t * diffuse
            concentration = 40.0 if scenario == "overlapping" else 500.0
            p = rng.dirichlet(concentration * centre)
        shares[i, :m] = np.sort(p)[::-1]
    return shares, counts, labels


def _search(shares, ks, method, seed, n_init):
    records = []
    by_rep = {}
    for r, representation in enumerate(("raw", "sqrt")):
        candidates = []
        for k in sorted(ks):
            fit = fit_profiles(shares, representation=representation, method=method,
                               k=int(k), seed=_seed(seed, r, int(k)), n_init=n_init)
            score = fit.diagnostics["hellinger_silhouette"]
            record = {"representation": representation, "k": int(k),
                      "score": float(score), "labels": np.asarray(fit.labels, dtype=int)}
            records.append(record)
            candidates.append(record)
        # Python max keeps the first (smallest k) for equal scores.
        by_rep[representation] = max(candidates, key=lambda row: row["score"])
    best = max(records, key=lambda row: row["score"])
    return {"records": records, "by_rep": by_rep,
            "statistic": best["score"], "best": best}


def _reference_data(counts, seed):
    rng = np.random.default_rng(seed)
    shares = np.zeros((len(counts), int(np.max(counts))), dtype=float)
    for i, m in enumerate(counts):
        shares[i, :m] = np.sort(rng.dirichlet(np.full(int(m), 2.0)))[::-1]
    return shares


def calibrate_reference(candidate_counts, ks=(2, 3, 4), method="pam",
                        replicates=39, seed=104729, n_init=10):
    """Run the complete configuration search on count-preserving references.

    This reference fixes observed support sizes and uses symmetric Dirichlet(2)
    profiles. It is not fitted to an arbitrary observed dataset. Rejection means
    incompatibility with this reference and does not prove a discrete typology.
    """
    counts = np.asarray(candidate_counts)
    if counts.ndim != 1 or len(counts) < 8 or not np.issubdtype(counts.dtype, np.integer):
        raise ValueError("candidate_counts must be a one-dimensional integer vector, n>=8")
    if np.any(counts < 2) or np.any(counts > 5):
        raise ValueError("pilot calibration supports candidate counts 2 through 5")
    replicates = _positive_integer(replicates, "replicates")
    statistics = []
    for b in range(replicates):
        reference = _reference_data(counts, _seed(seed, b, 0))
        statistics.append(_search(reference, ks, method, _seed(seed, b, 1),
                                  n_init)["statistic"])
    return {"statistics": statistics, "seed": int(seed), "replicates": int(replicates),
            "reference": "symmetric Dirichlet(alpha=2) within fixed candidate supports",
            "candidate_counts": counts.tolist(), "ks": list(map(int, ks)), "method": method,
            "n_init": int(n_init),
            "statistic": "maximum common Hellinger silhouette across raw/sqrt and all k"}


def _subsample_indices(counts, rng, fraction):
    retained = []
    for m in np.unique(counts):
        available = np.flatnonzero(counts == m)
        keep = max(1, int(np.floor(len(available) * fraction)))
        retained.extend(rng.choice(available, keep, replace=False).tolist())
    return np.sort(retained)


def _stabilities(shares, counts, selected, method, seed, resamples, n_init, fraction):
    values = {rep: [] for rep in ("raw", "sqrt")}
    for b in range(resamples):
        rng = np.random.default_rng(_seed(seed, b, 0))
        keep = _subsample_indices(counts, rng, fraction)
        for r, representation in enumerate(("raw", "sqrt")):
            reference = selected[representation]
            if len(keep) <= reference["k"]:
                raise ValueError("subsamples must contain more observations than k")
            fit = fit_profiles(shares[keep], representation=representation, method=method,
                               k=reference["k"], seed=_seed(seed, b, r + 1), n_init=n_init)
            values[representation].append(float(adjusted_rand_index(
                reference["labels"][keep], fit.labels)))
    return {rep: {"median_ari": float(np.median(scores)), "aris": scores}
            for rep, scores in values.items()}


def evaluate_protocol(shares, candidate_counts, calibration, seed=42,
                      stability_resamples=5, alpha=.05, agreement_threshold=.8,
                      stability_threshold=.8, score_threshold=.35,
                      subsample_fraction=.8):
    """Evaluate three abstaining baselines and the joint prototype protocol.

    Calibration must have matching support histogram and search settings. All
    thresholds are explicit operational choices. The default five resamples
    and 39 references are deliberately a small, coarse pilot.
    """
    from . import validate_ranked_shares
    original_counts = np.asarray(candidate_counts)
    shares = validate_ranked_shares(shares, candidate_counts=original_counts)
    counts = original_counts.astype(int)
    if np.any(counts < 2) or np.any(counts > 5):
        raise ValueError("pilot protocol supports candidate counts 2 through 5")
    reference_counts = np.asarray(calibration["candidate_counts"], dtype=int)
    if sorted(counts.tolist()) != sorted(reference_counts.tolist()):
        raise ValueError("calibration and observed candidate-count histograms must match")
    stability_resamples = _positive_integer(stability_resamples, "stability_resamples")
    if not 0 < alpha < 1 or not 0 < subsample_fraction < 1:
        raise ValueError("alpha and subsample_fraction must be in (0, 1)")
    for threshold in (agreement_threshold, stability_threshold):
        if not -1 <= threshold <= 1:
            raise ValueError("ARI thresholds must be in [-1, 1]")
    if not math.isfinite(score_threshold):
        raise ValueError("score_threshold must be finite")
    ref_stats = np.asarray(calibration["statistics"], dtype=float)
    if ref_stats.ndim != 1 or len(ref_stats) == 0 or not np.all(np.isfinite(ref_stats)):
        raise ValueError("calibration statistics must be a nonempty finite vector")
    search = _search(shares, calibration["ks"], calibration["method"],
                     _seed(seed, 0), calibration["n_init"])
    p_mc = float((1 + np.count_nonzero(ref_stats >= search["statistic"])) /
                 (len(ref_stats) + 1))
    by_rep = search["by_rep"]
    agreement = float(adjusted_rand_index(by_rep["raw"]["labels"],
                                          by_rep["sqrt"]["labels"]))
    stability = _stabilities(shares, counts, by_rep, calibration["method"],
                             _seed(seed, 1), stability_resamples,
                             calibration["n_init"], subsample_fraction)
    both_stable = all(x["median_ari"] >= stability_threshold for x in stability.values())
    best_rep = search["best"]["representation"]
    stable_best = stability[best_rep]["median_ari"] >= stability_threshold
    reference_supported = p_mc <= alpha
    agreement_supported = agreement >= agreement_threshold
    decisions = {
        "score_screen": search["statistic"] >= score_threshold,
        "stability_screen": bool(stable_best),
        "reference_screen": bool(reference_supported),
        "joint_protocol": bool(reference_supported and both_stable and agreement_supported),
    }
    if not reference_supported:
        status = "no_supported_grouping"
    elif not agreement_supported:
        status = "representation_sensitive"
    elif not both_stable:
        status = "unstable"
    else:
        status = "supported_under_declared_checks"
    return {
        "status": status, "decisions": decisions,
        "reference_tail_probability": p_mc,
        "reference_replicates": len(ref_stats),
        "reference_tail_resolution": 1.0 / (len(ref_stats) + 1),
        "search_statistic": search["statistic"],
        "cross_representation_ari": agreement,
        "stability": stability,
        "selected_representation": best_rep, "selected_k": search["best"]["k"],
        "selected_labels": search["best"]["labels"].tolist(),
        "selection_note": "Operational maximum in a declared reference geometry, not the best political representation",
        "representation_selections": {
            rep: {"k": row["k"], "score": row["score"], "labels": row["labels"].tolist()}
            for rep, row in by_rep.items()},
        "thresholds": {"alpha": alpha, "agreement": agreement_threshold,
                       "stability": stability_threshold, "score": score_threshold},
        "interpretation": "Model-dependent reference compatibility and reproducibility; not political truth",
    }


def load_benchmark_config(path=None):
    """Read the checked-in pilot configuration, or a user-supplied JSON file."""
    if path is None:
        path = Path(__file__).resolve().parents[2] / "configs" / "benchmark.json"
        if not path.exists():
            return json.loads(json.dumps(_BUNDLED_CONFIG))
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark(output=None, config=None, *, seed=None, repeats=None, n=None,
                  reference_replicates=None, stability_resamples=None):
    """Run the declared small pilot and return a JSON-serializable report.

    Passing overrides is useful for smoke tests, but changes the evaluated
    protocol. The effective configuration and its hash are always recorded.
    Calibration and evaluation streams have separate namespace seeds.
    """
    started = time.perf_counter()
    if config is None or isinstance(config, (str, Path)):
        config = load_benchmark_config(config)
    config = json.loads(json.dumps(config))
    overrides = {"evaluation_seed": seed, "repeats": repeats, "n": n,
                 "reference_replicates": reference_replicates,
                 "stability_resamples": stability_resamples}
    for key, value in overrides.items():
        if value is not None:
            config[key] = _positive_integer(value, key)
    for key in ("repeats", "n", "reference_replicates", "stability_resamples", "n_init"):
        config[key] = _positive_integer(config[key], key)
    # Generator constants and the paired representation search are fixed in v0.1.
    # Reject unsupported edits rather than recording settings that were ignored.
    for key in ("representations", "reference_concentration_per_component", "planted_profiles",
                "separated_total_concentration", "overlapping_total_concentration",
                "overlap_interpolation", "logistic_normal_sd", "baselines"):
        if config[key] != _BUNDLED_CONFIG[key]:
            raise ValueError(f"changing {key} is not supported by this pilot implementation")
    if len({config["development_seed"], config["calibration_seed"],
            config["evaluation_seed"]}) != 3:
        raise ValueError("development, calibration and evaluation seeds must differ")
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    cache = {}
    details = []
    runs = []
    for case_index, case in enumerate(config["cases"]):
        for repeat in range(config["repeats"]):
            data_seed = _seed(config["evaluation_seed"], case_index, repeat, 0)
            shares, counts, truth = generate_profiles(case["scenario"], n=config["n"],
                seed=data_seed, candidate_count=case["candidate_count"],
                imbalance=config["imbalance_fraction"])
            histogram = tuple(int(np.count_nonzero(counts == m)) for m in range(2, 6))
            key = (histogram, config["method"], tuple(config["ks"]))
            if key not in cache:
                calibration_seed = _seed(config["calibration_seed"], *histogram)
                cache[key] = calibrate_reference(counts, ks=tuple(config["ks"]),
                    method=config["method"], replicates=config["reference_replicates"],
                    seed=calibration_seed, n_init=config["n_init"])
            assessment = evaluate_protocol(shares, counts, cache[key],
                seed=_seed(config["evaluation_seed"], case_index, repeat, 1),
                stability_resamples=config["stability_resamples"],
                alpha=config["alpha"], agreement_threshold=config["agreement_threshold"],
                stability_threshold=config["stability_threshold"],
                score_threshold=config["score_threshold"],
                subsample_fraction=config["subsample_fraction"])
            recovery = (float(adjusted_rand_index(truth, assessment["selected_labels"]))
                        if truth is not None else None)
            for rule, retained in assessment["decisions"].items():
                runs.append({"case": case["case"], "scenario": case["scenario"],
                    "candidate_count": str(case["candidate_count"]), "repeat": repeat,
                    "data_seed": data_seed, "rule": rule, "retained": bool(retained),
                    "selected_k": assessment["selected_k"],
                    "recovery_ari": recovery,
                    "reference_tail_probability": assessment["reference_tail_probability"],
                    "search_statistic": assessment["search_statistic"],
                    "cross_representation_ari": assessment["cross_representation_ari"],
                    "raw_stability": assessment["stability"]["raw"]["median_ari"],
                    "sqrt_stability": assessment["stability"]["sqrt"]["median_ari"],
                    "protocol_status": assessment["status"]})
            details.append({"case": case["case"], "repeat": repeat,
                            "data_seed": data_seed, "assessment": assessment})
    summary = []
    for case in config["cases"]:
        for rule in config["baselines"]:
            subset = [row for row in runs if row["case"] == case["case"] and row["rule"] == rule]
            retained = [row for row in subset if row["retained"]]
            rate = float(np.mean([row["retained"] for row in subset]))
            recovery_all = [row["recovery_ari"] for row in subset if row["recovery_ari"] is not None]
            recovery_retained = [row["recovery_ari"] for row in retained if row["recovery_ari"] is not None]
            summary.append({"case": case["case"], "rule": rule, "replicates": len(subset),
                "retained": len(retained), "retention_rate": rate,
                "abstention_rate": 1 - rate,
                "reference_scenario_support_rate": rate if not case["planted"] else None,
                "mean_recovery_ari_all": float(np.mean(recovery_all)) if recovery_all else None,
                "mean_recovery_ari_retained": float(np.mean(recovery_retained)) if recovery_retained else None,
                "retained_k2_rate": float(np.mean([row["retained"] and row["selected_k"] == 2
                                                  for row in subset])) if case["planted"] else None})
    result = {"schema_version": 1, "effective_config": config,
              "effective_config_sha256": hashlib.sha256(encoded).hexdigest(),
              "summary": summary, "runs": runs, "details": details,
              "calibrations": list(cache.values()),
              "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                          "elapsed_seconds": time.perf_counter() - started},
              "interpretation_limits": config["interpretation_limits"]}
    if output is not None:
        target = Path(output)
        target.mkdir(parents=True, exist_ok=True)
        (target / "benchmark_results.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        _write_csv(target / "benchmark_summary.csv", summary)
        _write_csv(target / "benchmark_runs.csv", runs)
    return result
