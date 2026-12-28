"""Exercise the public CSV/CLI workflow, including a rejected input."""
import csv
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from electoral_profiles.cli import main


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "synthetic_candidates.csv"


class CliTests(unittest.TestCase):
    def call_cli(self, arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_validate_synthetic_input(self):
        code, stdout, _ = self.call_cli(["validate", str(EXAMPLE)])
        self.assertEqual(code, 0)
        result = json.loads(stdout)
        self.assertTrue(result["valid"])
        self.assertEqual(result["contests"], 16)
        self.assertEqual(result["candidate_numbers"], [2, 3, 4, 5])

    def test_validation_rejects_negative_votes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.csv"
            path.write_text("contest_id,candidate,votes\nA,one,-1\nA,two,10\n", encoding="utf-8")
            code, _, stderr = self.call_cli(["validate", str(path)])
            self.assertEqual(code, 2)
            self.assertTrue(stderr)

    def test_compare_exports_assignments_and_reproducible_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "results"
            args = ["compare", str(EXAMPLE), "--output", str(output), "--ks", "2",
                    "--methods", "pam", "--seed", "123", "--resamples", "0"]
            self.assertEqual(self.call_cli(args)[0], 0)
            metadata = json.loads((output / "run_metadata.json").read_text())
            self.assertEqual(metadata["seed"], 123)
            self.assertEqual(len(metadata["input_sha256"]), 64)
            with (output / "memberships.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 32)
            self.assertEqual(len({row["configuration"] for row in rows}), 2)
            first = (output / "result.json").read_bytes()
            self.assertEqual(self.call_cli(args)[0], 0)
            self.assertEqual((output / "result.json").read_bytes(), first)
            for name in ("metrics.csv", "representation_comparisons.csv"):
                self.assertTrue((output / name).exists())

    def test_skipped_identical_profiles_remain_exportable(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "identical.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["contest_id", "candidate", "votes"])
                for contest in range(5):
                    writer.writerow([f"S{contest}", "A", 60])
                    writer.writerow([f"S{contest}", "B", 40])
            output = Path(folder) / "results"
            code, _, stderr = self.call_cli(["compare", str(path), "--output", str(output),
                                            "--ks", "2", "--methods", "pam"])
            self.assertEqual(code, 0, stderr)
            with (output / "metrics.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(row["status"] == "skipped" for row in rows))
            with (output / "memberships.csv").open(newline="") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 0)

    def test_benchmark_cli_exports_effective_configuration(self):
        with tempfile.TemporaryDirectory() as folder:
            code, stdout, stderr = self.call_cli(["benchmark", "--output", folder,
                "--seed", "901", "--n", "12", "--repeats", "1",
                "--reference-replicates", "3", "--stability-resamples", "1"])
            self.assertEqual(code, 0, stderr)
            report = json.loads(stdout)
            self.assertEqual(report["datasets"], 9)
            payload = json.loads((Path(folder) / "benchmark_results.json").read_text())
            self.assertEqual(payload["effective_config"]["evaluation_seed"], 901)
            self.assertEqual(payload["effective_config"]["n"], 12)


if __name__ == "__main__":
    unittest.main()
