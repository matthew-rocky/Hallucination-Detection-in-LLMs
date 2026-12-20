"""Check the public score tables without model downloads."""
import json
from pathlib import Path
import unittest

from benchmarks.publish_scores import verify


class PublishedResultsTests(unittest.TestCase):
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
