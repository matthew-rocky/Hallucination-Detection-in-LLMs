"""Calibration, inference and request-isolation contracts."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from detectors.base import make_result
from detectors.calibration import fit
from detectors.entailment import review_hits
from retrieval.chunking import make_text_doc
from retrieval.indexing import VectorIndex, request_index_cache


class ReliabilityTests(unittest.TestCase):
    def result(self, score=.1, **metadata):
        return make_result(method_name="Example", family="grounded", score=score,
                           confidence=.99, metadata=metadata, evidence_used="source",
                           summary="Example", explanation="test", limitations="none")

    @patch.dict(os.environ, {"HD_CALIBRATION_PATH": "", "HD_NLI_MODE": "off"})
    def test_uncalibrated_indicator_not_displayed_as_confidence(self):
        result = self.result()
        self.assertIsNone(result["confidence"])
        self.assertEqual(result["metadata"]["heuristic_indicator"], .99)
        self.assertEqual(self.result(.33)["label"], "Low")
        self.assertEqual(self.result(.66)["label"], "Medium")
        self.assertEqual(self.result(.661)["label"], "High")

    @patch.dict(os.environ, {"HD_NLI_MODE": "off"})
    def test_calibration_abstains_on_unknown_runtime_or_truncated_input(self):
        rows = [dict(method="Example", pair_id=f"pair-{i}", label=label,
                     risk_score=80 if label or i % 2 else 10,
                     status="ok", backend={"implementation_status": "implemented", "nli_backend": "rules"})
                for i in range(100) for label in (0, 1)]
        with self.assertRaises(ValueError):
            fit(rows + [rows[0]], "demo")
        with tempfile.TemporaryDirectory() as td:
            f = Path(td, "confidence.json")
            f.write_text(json.dumps(fit(rows, "demo")), encoding="utf-8")
            with patch.dict(os.environ, {"HD_CALIBRATION_PATH": str(f)}):
                score = self.result()["confidence"]
                self.assertTrue(.9 < score < 1)
                self.assertIsNone(self.result(.5)["confidence"])
                self.assertIsNone(self.result(retrieval_backend="new")["confidence"])
                self.assertIsNone(self.result(claim_coverage={"unchecked": 1})["confidence"])
                self.assertEqual(self.result()["risk_score"], 10)
            with patch.dict(os.environ, {"HD_CALIBRATION_PATH": str(f.with_suffix(".missing"))}):
                self.assertIsNone(self.result()["confidence"])

    def test_index_isolation(self):
        doc = make_text_doc(title="sample", text="An example source document.", source_type="evidence")
        def index():
            return VectorIndex.from_documents([doc], preferred_backend="tfidf")
        with request_index_cache():
            one = index()
            self.assertIs(one, index())
            with request_index_cache():
                self.assertIsNot(one, index())
            self.assertIs(one, index())
        self.assertIsNot(one, index())

    @patch("detectors.entailment.predict")
    def test_neutral_does_not_equal_contradiction(self, predict):
        hits = [dict(text="An apple is red.", grounding_status="supported",
                     decisive_contradiction=False, combined_support=.6, contradiction_cues=[])]
        predict.return_value = [dict(neutral=.98, entailment=.01, contradiction=.01)]
        review_hits(hits, "The apple tastes sweet.")
        self.assertEqual(hits[0]["grounding_status"], "insufficient evidence")
        predict.return_value = [dict(neutral=.01, entailment=.01, contradiction=.98)]
        review_hits(hits, "No apple is red.")
        self.assertEqual(hits[0]["grounding_status"], "contradicted")
        self.assertTrue(hits[0]["decisive_contradiction"])
