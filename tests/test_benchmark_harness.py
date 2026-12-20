"""Sanity tests for the benchmark harness, run against the synthetic dataset for speed."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from benchmarks.datasets import BenchmarkExample, generate_synthetic_dataset, load_dataset
from benchmarks.fixtures import PAIRS
from benchmarks.metrics import compute_auroc, compute_confusion, compute_metrics, sweep_best_threshold
from benchmarks.run_benchmark import BASELINES, METHOD_RUNNERS, SEP, evaluate_method, main
from data.sample_cases import SAMPLE_CASES


class SyntheticDatasetTests(unittest.TestCase):
    def test_transfer_and_regression_have_separate_sources_and_complete_pairs(self):
        used = {x.source_text for x in generate_synthetic_dataset()}
        for name, expected in [("regression", 40), ("transfer", 18)]:
            examples, _ = load_dataset(name, None)
            self.assertEqual(len(examples), expected * 2)
            for a, b in zip(examples[::2], examples[1::2]):
                self.assertEqual((a.label, b.label), (0, 1))
                self.assertEqual((a.question, a.source_text), (b.question, b.source_text))
                self.assertNotIn(a.source_text, used)
                used.add(a.source_text)
                if name == "transfer":
                    self.assertEqual(len(a.answer.split()), len(b.answer.split()))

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

    def test_synthetic_labels_and_controls_match_authored_pairs(self):
        examples = generate_synthetic_dataset()
        self.assertEqual(len(examples), 2 * len(PAIRS))
        self.assertEqual(len({item.question for item in examples}), len(PAIRS))
        self.assertEqual(len({item.example_id for item in examples}), len(examples))
        demo_questions = {item["question"] for item in SAMPLE_CASES}
        for item, good, bad in zip(PAIRS, examples[::2], examples[1::2]):
            self.assertNotIn(item.question, demo_questions)
            self.assertEqual((good.label, bad.label), (0, 1))
            self.assertEqual((good.answer, bad.answer), (item.faithful, item.unsupported))
            self.assertNotEqual(good.answer, bad.answer)
            self.assertEqual(good.pair_id, bad.pair_id)
            self.assertEqual(good.sampled_answers_text, bad.sampled_answers_text)
            self.assertTrue(item.source)
            for answer in (good, bad):
                self.assertEqual(answer.source_text, item.source)
                self.assertEqual(answer.evidence_text, item.source)
                self.assertEqual(answer.question, item.question)
            self.assertEqual(len(good.answer.split()), len(bad.answer.split()))
            self.assertEqual(good.answer[-1], bad.answer[-1])
        self.assertEqual(generate_synthetic_dataset(limit=5), examples[:4])
        self.assertEqual(evaluate_method("Flag everything", examples)["f1"], 0.6667)
        for control in ("Ends in a period", "Word count (at least 5)"):
            self.assertEqual(evaluate_method(control, examples)["auroc"], 0.5)

    def test_halueval_pairs_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp) / "qa.jsonl"
            output = Path(temp) / "results.json"
            with patch("benchmarks.datasets.HALUEVAL_QA_CACHE", cache), \
                    patch("benchmarks.datasets._download", return_value=False):
                self.assertEqual(main(["--dataset", "halueval_qa", "--output", str(output)]), 1)
                self.assertFalse(output.exists())
                self.assertFalse(output.with_suffix(".md").exists())
                row = {"question": "Which fruit?", "knowledge": "The fruit is a pear.",
                       "right_answer": "pear", "hallucinated_answer": "plum"}
                cache.write_text(json.dumps(row) + "\n{}\n", encoding="utf-8")
                examples, _ = load_dataset("halueval_qa", 1)
                self.assertEqual([(e.answer, e.label) for e in examples], [("pear", 0), ("plum", 1)])
                self.assertFalse(load_dataset("halueval_qa", 2)[0])
                cache.write_text(json.dumps(dict(row, right_answer=None)), encoding="utf-8")
                self.assertFalse(load_dataset("halueval_qa", None)[0])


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

    def test_auroc_ties_receive_half_credit(self):
        self.assertEqual(compute_auroc([10, 10, 20, 20], [0, 1, 0, 1]), 0.5)

    def test_sweep_best_threshold_returns_valid_metrics(self):
        scores = [5.0, 15.0, 60.0, 95.0]
        labels = [0, 1, 0, 1]
        threshold, metrics, confusion = sweep_best_threshold(scores, labels)
        self.assertGreaterEqual(threshold, 0.0)
        self.assertLessEqual(threshold, 100.0)
        self.assertGreaterEqual(metrics["f1"], 0.0)
        self.assertEqual(sum(confusion.values()), len(scores))


class BenchmarkHarnessEndToEndTests(unittest.TestCase):
    def test_sep_receives_samples_and_only_allowed_fields(self):
        examples = generate_synthetic_dataset(limit=4)
        runner = Mock(return_value={"available": True, "risk_score": 50})
        with patch.dict(METHOD_RUNNERS, {SEP: runner}):
            result = evaluate_method(SEP, examples)
        self.assertEqual(result["confusion_matrix"], {"tp": 2, "fp": 2, "fn": 0, "tn": 0})
        for call, example in zip(runner.call_args_list, examples):
            expected = {"question", "answer", "source_text", "evidence_text"}
            if example.sampled_answers_text:
                expected.add("sampled_answers_text")
                self.assertEqual(call.kwargs["sampled_answers_text"], example.sampled_answers_text)
            self.assertEqual(set(call.kwargs), expected)

    def test_missing_and_invalid_scores_are_visible(self):
        log = io.StringIO()
        runner = Mock(side_effect=[
            {"available": True, "risk_score": 49, "confidence": 0.45,
             "metadata": {"result_origin": "test", "nli_backend": "test-nli", "num_samples": 3}},
            {"available": True, "risk_score": 50},
            {"available": False, "summary": "missing evidence"},
            RuntimeError("failed"),
            {"available": True, "risk_score": float("nan")},
            {"available": True, "risk_score": 101},
        ])
        with patch.dict(METHOD_RUNNERS, {SEP: runner}):
            result = evaluate_method(SEP, generate_synthetic_dataset(limit=6), log)
        self.assertEqual((result["n_evaluated"], result["n_unavailable"], result["n_errors"]), (2, 1, 3))
        self.assertEqual(result["n_complete_pairs"], 1)
        self.assertEqual(result["both_correct_rate"], 1.0)
        self.assertEqual(result["backend_counts"]["result_origin"], {"test": 1})
        rows = [json.loads(line) for line in log.getvalue().splitlines()]
        self.assertEqual([row["prediction"] for row in rows], [0, 1, None, None, None, None])
        self.assertEqual(rows[0]["confidence"], 0.45)
        self.assertIsNone(rows[1]["confidence"])
        self.assertEqual(rows[0]["backend"]["nli_backend"], "test-nli")
        self.assertEqual(rows[0]["backend"]["sample_count"], 3)
        self.assertIn("failed", rows[3]["reason"])

    def test_evaluate_single_method_on_synthetic_subset(self):
        examples = generate_synthetic_dataset(limit=2)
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
            predictions = output_path.with_suffix(".jsonl")
            exit_code = main(
                [
                    "--dataset",
                    "synthetic",
                    "--limit",
                    "4",
                    "--methods",
                    "Internal-Signal Baseline,Source-Grounded Consistency",
                    "--output",
                    str(output_path),
                    "--predictions",
                    str(predictions),
                ]
            )
            self.assertEqual(exit_code, 0)
            self.assertTrue(output_path.exists())
            markdown_path = output_path.with_suffix(".md")
            self.assertTrue(markdown_path.exists())

            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["dataset"], "synthetic")
            self.assertEqual(payload["provenance"]["origin"], "synthetic_v2")
            self.assertEqual(len(payload["provenance"]["examples_sha256"]), 64)
            self.assertEqual(len(payload["baselines"]), len(BASELINES))
            self.assertEqual(len(predictions.read_text(encoding="utf-8").splitlines()), 4 * (2 + len(BASELINES)))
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
