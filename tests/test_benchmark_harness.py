"""Sanity tests for the benchmark harness, run against the synthetic dataset for speed."""

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.datasets import BenchmarkExample, generate_synthetic_dataset
from benchmarks.metrics import compute_auroc, compute_confusion, compute_metrics, sweep_best_threshold
from benchmarks.run_benchmark import evaluate_method, main


class SyntheticDatasetTests(unittest.TestCase):
    def test_generates_labeled_examples(self):
        examples = generate_synthetic_dataset(limit=20)
        self.assertGreater(len(examples), 0)
        self.assertLessEqual(len(examples), 20)
        for example in examples:
            self.assertIsInstance(example, BenchmarkExample)
            self.assertIn(example.label, (0, 1))
            self.assertTrue(example.question)
            self.assertTrue(example.answer)

    def test_contains_both_classes(self):
        examples = generate_synthetic_dataset()
        labels = {example.label for example in examples}
        self.assertEqual(labels, {0, 1})


class MetricsTests(unittest.TestCase):
    def test_confusion_and_metrics(self):
        confusion = compute_confusion([1, 1, 0, 0], [1, 0, 0, 1])
        self.assertEqual(confusion, {"tp": 1, "fp": 1, "fn": 1, "tn": 1})
        metrics = compute_metrics(confusion)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["accuracy"], 0.5)

    def test_auroc_perfect_separation(self):
        scores = [10.0, 20.0, 80.0, 90.0]
        labels = [0, 0, 1, 1]
        auroc = compute_auroc(scores, labels)
        self.assertAlmostEqual(auroc, 1.0)

    def test_auroc_single_class_returns_none(self):
        self.assertIsNone(compute_auroc([10.0, 20.0], [1, 1]))

    def test_sweep_best_threshold_returns_valid_metrics(self):
        scores = [5.0, 15.0, 60.0, 95.0]
        labels = [0, 1, 0, 1]
        threshold, metrics, confusion = sweep_best_threshold(scores, labels)
        self.assertGreaterEqual(threshold, 0.0)
        self.assertLessEqual(threshold, 100.0)
        self.assertGreaterEqual(metrics["f1"], 0.0)
        self.assertEqual(sum(confusion.values()), len(scores))


class BenchmarkHarnessEndToEndTests(unittest.TestCase):
    def test_evaluate_single_method_on_synthetic_subset(self):
        examples = generate_synthetic_dataset(limit=20)
        result = evaluate_method("Internal-Signal Baseline", examples)
        self.assertEqual(result["method"], "Internal-Signal Baseline")
        self.assertEqual(result["n_examples"], len(examples))
        self.assertIn("n_evaluated", result)
        if "note" not in result:
            for key in ("precision", "recall", "f1", "accuracy"):
                self.assertGreaterEqual(result[key], 0.0)
                self.assertLessEqual(result[key], 1.0)
            self.assertIn("confusion_matrix", result)
            self.assertIn("best_f1_threshold", result)

    def test_cli_runs_end_to_end_and_writes_output(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "synthetic_smoke.json"
            exit_code = main(
                [
                    "--dataset",
                    "synthetic",
                    "--limit",
                    "20",
                    "--methods",
                    "Internal-Signal Baseline,Source-Grounded Consistency",
                    "--output",
                    str(output_path),
                ]
            )
            self.assertEqual(exit_code, 0)
            self.assertTrue(output_path.exists())
            markdown_path = output_path.with_suffix(".md")
            self.assertTrue(markdown_path.exists())

            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["dataset"], "synthetic")
            self.assertGreater(payload["n_examples"], 0)
            self.assertEqual(len(payload["methods"]), 2)
            method_names = {row["method"] for row in payload["methods"]}
            self.assertEqual(method_names, {"Internal-Signal Baseline", "Source-Grounded Consistency"})

            markdown_text = markdown_path.read_text(encoding="utf-8")
            self.assertIn("Benchmark results: synthetic", markdown_text)
            self.assertIn("Internal-Signal Baseline", markdown_text)

    def test_cli_rejects_unknown_method(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "synthetic_smoke.json"
            exit_code = main(
                [
                    "--dataset",
                    "synthetic",
                    "--limit",
                    "5",
                    "--methods",
                    "Not A Real Method",
                    "--output",
                    str(output_path),
                ]
            )
            self.assertEqual(exit_code, 2)
            self.assertFalse(output_path.exists())


if __name__ == "__main__":
    unittest.main()
