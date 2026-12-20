"""Coverage and aggregation checks across the grounded workflows."""

import unittest
from unittest.mock import patch

from detectors.cove import run_cove_detector
from detectors.critic import critique_stage, run_critic_detector
from detectors.retrieval_check import run_retrieval_check
from methods.rag_check import _classify_rag_claim, run_rag
from methods.source_check import run_source
from methods.verify_flow import run_verify
from retrieval.embeddings import TfidfEmbedder
from utils.scoring_utils import apply_claim_coverage, score_with_conflicts
from utils.text_utils import chunk_text, extract_claims


GROUNDING = (run_source, run_retrieval_check, run_rag, run_verify, run_cove_detector, run_critic_detector)


class ClaimIntegrityTests(unittest.TestCase):
    def test_short_follow_up(self):
        self.assertEqual(
            extract_claims("The board held a meeting. It approved."),
            ["The board held a meeting.", "It approved."],
        )

    def test_character_budget_does_not_skip_sentences(self):
        self.assertEqual(
            chunk_text("First sentence. Second sentence. Third sentence.", max_chars=17, overlap=0),
            ["First sentence.", "Second sentence.", "Third sentence."],
        )

    def test_missing_checks_and_flags_keep_their_positions(self):
        value = score_with_conflicts([None, 8, 97], ["not_checked", "supported", "contradicted"])
        self.assertEqual(value, 97)
        score, summary, coverage = apply_claim_coverage(
            "The board met. It voted.",
            [{"score": 8, "status": "supported"}, {"score": None, "status": "not_checked"}],
            8,
            "One check failed.",
        )
        self.assertEqual(coverage, {"total": 2, "checked": 1, "unchecked": 1, "truncated": False})
        self.assertGreaterEqual(score, 50)
        self.assertIn("1 of 2", summary)

    def test_unrelated_numbers_are_not_proof_of_contradiction(self):
        output = {
            "claim": "The bus carries 30 passengers.",
            "best_hit": {"text": "The shop hired 20 employees."},
            "grounding": {"status": "insufficient evidence"},
            "tool_results": [
                {"tool_name": "local_retrieval", "message": "No relevant passage."},
                {"tool_name": "calculator_numeric_check", "status": "mismatch"},
            ],
        }
        self.assertEqual(critique_stage([output])[0]["status"], "insufficient evidence")

    def test_rag_cites_the_selected_hit(self):
        first = {"text": "The park is open.", "chunk_id": "A", "score": 0.86}
        decisive = {"text": "The park closes on Sunday.", "chunk_id": "B", "score": 0.82}
        step = {"retrieved_hits": [first, decisive], "selected_hit": decisive}
        result = _classify_rag_claim(step, {"status": "contradicted"})
        self.assertEqual(result["best_match"], "[B] The park closes on Sunday.")

    @patch("utils.text_utils.get_st_model", return_value=None)
    @patch("retrieval.indexing.make_embedder", side_effect=lambda **kwargs: TfidfEmbedder())
    def test_unrelated_extra_claim_is_flagged_separately(self, *_):
        source = "The gallery opened in May."
        for runner in GROUNDING:
            with self.subTest(method=runner.__name__):
                result = runner(question="What happened?", answer=source + " Visitors received flowers.",
                                source_text=source, evidence_text=source)
                self.assertGreaterEqual(result["risk_score"], 50)
                self.assertNotEqual(result["claim_findings"][1]["status"], "contradicted")
                self.assertEqual(result["metadata"]["claim_coverage"]["checked"], 2)

    @patch("utils.text_utils.get_st_model", return_value=None)
    @patch("retrieval.indexing.make_embedder", side_effect=lambda **kwargs: TfidfEmbedder())
    def test_capped_answers_cannot_appear_fully_verified(self, *_):
        source = "The gallery opened in May."
        answer = " ".join([source] * 12 + ["The director resigned."])
        for runner in GROUNDING:
            with self.subTest(method=runner.__name__):
                result = runner(question="What happened?", answer=answer, source_text=source, evidence_text=source)
                coverage = result["metadata"]["claim_coverage"]
                self.assertTrue(coverage["truncated"])
                self.assertEqual(coverage["total"], 13)
                self.assertEqual(coverage["checked"], 6 if runner is run_cove_detector else 12)
                self.assertIn("Partial review", result["summary"])
                self.assertNotEqual(result["risk_label"], "Low")
