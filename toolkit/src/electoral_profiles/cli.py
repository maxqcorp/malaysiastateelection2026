"""Command-line entry points for reproducible electoral profile comparisons."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

from . import __version__, compare_profiles, from_candidate_csv


def _json_safe(value: Any) -> Any:
    """Convert NumPy scalars/arrays and non-finite diagnostics to portable JSON."""
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(_json_safe(payload), indent=2, ensure_ascii=False,
                               allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict], fallback_fields: list[str]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row)) or fallback_fields
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(_json_safe(value), ensure_ascii=False)
                             if isinstance(value, (dict, list, tuple)) else value
                             for key, value in row.items()})


def _configuration_rows(result: dict) -> list[dict]:
    configurations = result.get("configurations", [])
    if isinstance(configurations, dict):
        return [dict(value, configuration=key) for key, value in configurations.items()]
    return configurations


def _export_comparison(output: Path, dataset: Any, result: dict, args: argparse.Namespace) -> None:
    output.mkdir(parents=True, exist_ok=True)
    result = _json_safe(result)
    configurations = _configuration_rows(result)
    metrics, memberships = [], []
    for index, configuration in enumerate(configurations):
        parameters = configuration.get("parameters", {})
        method = configuration.get("method", parameters.get("method", ""))
        representation = configuration.get("representation", parameters.get("representation", ""))
        k = configuration.get("k", parameters.get("k", ""))
        identifier = configuration.get("configuration", configuration.get(
            "configuration_id", configuration.get("id", f"{representation}|{method}|k={k}|index={index}")))
        row = {"configuration": identifier, "representation": representation,
               "method": method, "k": k}
        for key, value in configuration.items():
            if key not in {"labels", "parameters", "metrics", "diagnostics"}:
                row[key] = value
        row.update(configuration.get("diagnostics", {}))
        row.update(configuration.get("metrics", {}))
        metrics.append(row)
        for contest_index, label in enumerate(configuration.get("labels") or []):
            memberships.append({
                "contest_id": dataset.ids[contest_index],
                "state": dataset.states[contest_index] if len(dataset.states) else "",
                "candidate_count": int(dataset.candidate_counts[contest_index]),
                "configuration": identifier, "representation": representation,
                "method": method, "k": k, "cluster": label,
            })
    comparisons = result.get("representation_comparisons", [])
    if isinstance(comparisons, dict):
        comparisons = [dict(value, comparison=key) for key, value in comparisons.items()]
    metadata = dict(result.get("metadata", {}))
    metadata.update({
        "toolkit_version": __version__, "input_file": str(Path(args.input)),
        "input_sha256": hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
        "contests": len(dataset.ids), "candidate_rows": int(sum(dataset.candidate_counts)),
        "seed": args.seed, "n_init": args.n_init, "resamples": args.resamples,
        "source_verification": "Input validation checks arithmetic and schema; it does not verify source records.",
    })
    _write_json(output / "result.json", result)
    _write_json(output / "run_metadata.json", metadata)
    _write_csv(output / "metrics.csv", metrics, ["configuration", "representation", "method", "k"])
    _write_csv(output / "memberships.csv", memberships,
               ["contest_id", "state", "candidate_count", "configuration", "representation", "method", "k", "cluster"])
    _write_csv(output / "representation_comparisons.csv", comparisons,
               ["method", "k", "ari"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="electoral-profiles",
        description="Validate candidate vote tables and compare ranked-share clusterings.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="Check a candidate CSV and summarize its contests.")
    validate.add_argument("input", help="CSV with contest_id, candidate, votes and optional state.")
    compare = commands.add_parser("compare", help="Run the declared clustering comparisons and export files.")
    compare.add_argument("input", help="Candidate CSV; one candidate per row.")
    compare.add_argument("--output", required=True, help="Directory for results.")
    compare.add_argument("--ks", nargs="+", type=int, default=[2, 3], metavar="K")
    compare.add_argument("--methods", nargs="+", choices=["pam", "kmeans", "average_linkage"],
                         default=["pam", "kmeans", "average_linkage"])
    compare.add_argument("--representations", nargs="+", choices=["raw", "sqrt"], default=["raw", "sqrt"])
    compare.add_argument("--seed", type=int, default=42)
    compare.add_argument("--n-init", type=int, default=10)
    compare.add_argument("--resamples", type=int, default=0,
                         help="Number of subsampling comparisons (default: 0).")
    benchmark = commands.add_parser("benchmark", help="Run the documented synthetic validation experiment.")
    benchmark.add_argument("--output", required=True, help="Directory for benchmark results.")
    benchmark.add_argument("--config", help="Optional benchmark configuration JSON.")
    benchmark.add_argument("--seed", type=int, default=None)
    benchmark.add_argument("--repeats", type=int, default=None)
    benchmark.add_argument("--n", type=int, default=None)
    benchmark.add_argument("--reference-replicates", type=int, default=None)
    benchmark.add_argument("--stability-resamples", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "benchmark":
            from .benchmark import run_benchmark
            result = run_benchmark(output=args.output, config=args.config,
                seed=args.seed, repeats=args.repeats, n=args.n,
                reference_replicates=args.reference_replicates,
                stability_resamples=args.stability_resamples)
            print(json.dumps({"output": str(Path(args.output).resolve()),
                "cases": len(result["effective_config"]["cases"]),
                "datasets": len(result["details"]),
                "effective_config_sha256": result["effective_config_sha256"],
                "scope": "Results are conditional on the stated generators and reference model."}, indent=2))
            return 0
        dataset = from_candidate_csv(args.input)
        if args.command == "validate":
            summary = {
                "valid": True, "contests": len(dataset.ids),
                "candidate_rows": int(sum(dataset.candidate_counts)),
                "share_dimensions": int(dataset.shares.shape[1]),
                "candidate_numbers": sorted(set(int(value) for value in dataset.candidate_counts)),
                "states": sorted(set(str(value) for value in dataset.states if value)),
                "metadata": dataset.metadata,
                "scope": "Schema and arithmetic validation; source accuracy requires a separate audit.",
            }
            print(json.dumps(_json_safe(summary), indent=2, ensure_ascii=False, allow_nan=False))
            return 0
        if args.resamples < 0:
            raise ValueError("--resamples must be nonnegative")
        if args.n_init < 1:
            raise ValueError("--n-init must be positive")
        result = compare_profiles(dataset.shares, ks=tuple(args.ks), methods=tuple(args.methods),
            representations=tuple(args.representations), seed=args.seed, n_init=args.n_init,
            resamples=args.resamples, candidate_counts=dataset.candidate_counts, states=dataset.states)
        output = Path(args.output)
        _export_comparison(output, dataset, result, args)
        print(json.dumps({"output": str(output.resolve()), "contests": len(dataset.ids),
                          "configurations": len(_configuration_rows(result))}, indent=2))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(f"electoral-profiles: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
