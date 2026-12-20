"""Check the public score tables without model downloads."""
import json
from pathlib import Path
import unittest

from benchmarks.publish_scores import verify
from benchmarks.metrics import metrics_at_threshold


class PublishedResultsTests(unittest.TestCase):
    def test_nli_runs_used_same_inputs_and_reproduce_each_confusion_matrix(self):
        root = Path(__file__).resolve().parents[1] / "benchmarks" / "results"
        results = json.loads((root / "nli_comparison.json").read_text(encoding="utf-8"))
        self.assertEqual({r["dataset"] for r in results}, {"transfer", "synthetic", "halueval_qa"})
        for comparison in results:
            name = comparison["dataset"]
            filename = "halueval_holdout" if name == "halueval_qa" else f"{name}_results"
            rows = json.loads((root / f"{filename}.scores.json").read_text(encoding="utf-8"))
            self.assertEqual(rows["examples_sha256"], comparison["provenance"]["examples_sha256"])
            self.assertEqual(len(comparison["runs"]), 2)
            for run in comparison["runs"]:
                scores = run["scores_in_dataset_order"]
                self.assertEqual(len(scores), len(rows["labels"]))
                metrics, counts = metrics_at_threshold(scores, rows["labels"], comparison["threshold"])
                self.assertEqual(counts, run["confusion"])
                self.assertEqual(metrics, run["metrics"])

    def test_aggregate_metrics_match_all_published_scores(self):
        root = Path(__file__).resolve().parents[1] / "benchmarks" / "results"
        ids = set()
        for dataset in ("halueval_qa_results", "halueval_holdout", "synthetic_results",
                        "transfer_results", "regression_results"):
            with self.subTest(dataset=dataset):
                scores = json.loads((root / f"{dataset}.scores.json").read_text(encoding="utf-8"))
                summary = json.loads((root / f"{dataset}.json").read_text(encoding="utf-8"))
                verify(summary, scores)
                self.assertTrue(ids.isdisjoint(scores["example_ids"]))
                ids.update(scores["example_ids"])
