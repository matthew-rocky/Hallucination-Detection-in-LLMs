"""Regression tests for the entity-substitution consistency layer (utils.grounding_utils)."""

import unittest

from methods.rag_check import run_rag
from methods.retrieval_check import run_retrieval
from methods.source_check import run_source
from methods.verify_flow import run_verify
from utils.grounding_utils import entity_substitution_cues


RIVERDALE_QUESTION = "Who designed the Riverdale Bridge and when did it open?"
RIVERDALE_SOURCE = (
    "The Riverdale Bridge was designed by engineer Laura Chen and opened in 1998. "
    "It spans 420 metres across the Miskan River."
)
RIVERDALE_ENTITY_SWAP_ANSWER = "The Riverdale Bridge opened in 1998 and was designed by Marcus Webb."
RIVERDALE_FAITHFUL_ANSWER = "The Riverdale Bridge was designed by Laura Chen and opened in 1998."
RIVERDALE_NUMERIC_SWAP_ANSWER = "The Riverdale Bridge opened in 1998 and spans 250 metres across the Miskan River."


class EntitySubstitutionCuesTests(unittest.TestCase):
    """Direct unit tests on the low-level entity_substitution_cues() helper."""

    def test_entity_swap_detected(self):
        cues = entity_substitution_cues(
            "The Riverdale Bridge was designed by Marcus Webb.",
            "The Riverdale Bridge was designed by Laura Chen.",
        )
        self.assertTrue(any("designer" in cue for cue in cues))

    def test_matching_entity_not_flagged(self):
        cues = entity_substitution_cues(
            "The Riverdale Bridge was designed by Laura Chen.",
            "The Riverdale Bridge was designed by engineer Laura Chen.",
        )
        self.assertEqual(cues, [])

    def test_surname_only_mention_not_flagged(self):
        """A short-form mention (surname only) of the same person should not be a false positive."""
        cues = entity_substitution_cues(
            "The bridge was designed by Chen.",
            "The Riverdale Bridge was designed by Laura Chen.",
        )
        self.assertEqual(cues, [])

    def test_entity_present_but_in_a_different_role(self):
        """Marcus Webb genuinely appears in the evidence, but as engineer, not designer."""
        cues = entity_substitution_cues(
            "The Riverdale Bridge was designed by Marcus Webb.",
            "The Riverdale Bridge was designed by Laura Chen. The bridge was engineered by Marcus Webb.",
        )
        self.assertTrue(any("designer" in cue for cue in cues))

    def test_multi_entity_answer_flags_only_the_swapped_role(self):
        claim = "The museum was designed by Marcus Webb and directed by Elena Ruiz."
        reference = "The museum was designed by Laura Chen and directed by Elena Ruiz."
        cues = entity_substitution_cues(claim, reference)
        self.assertEqual(len(cues), 1)
        self.assertIn("designer", cues[0])

    def test_question_supplied_entity_is_not_penalized(self):
        claim = "The Riverdale Bridge was designed by Marcus Webb."
        reference = "The Riverdale Bridge was designed by Laura Chen."
        question = "Was the Riverdale Bridge designed by Marcus Webb?"

        cues_without_question = entity_substitution_cues(claim, reference)
        cues_with_question = entity_substitution_cues(claim, reference, question)

        self.assertTrue(any("designer" in cue for cue in cues_without_question))
        self.assertEqual(cues_with_question, [])

    def test_no_role_language_returns_no_cues(self):
        cues = entity_substitution_cues(
            "The museum is open on weekends.",
            "The museum is closed on weekdays.",
        )
        self.assertEqual(cues, [])


class EntitySubstitutionEndToEndTests(unittest.TestCase):
    """End-to-end checks that the entity swap is caught at High risk across all four detectors."""

    def test_source_grounded_entity_swap_is_high(self):
        result = run_source(
            question=RIVERDALE_QUESTION,
            answer=RIVERDALE_ENTITY_SWAP_ANSWER,
            source_text=RIVERDALE_SOURCE,
        )
        self.assertGreaterEqual(result["risk_score"], 85.0)
        self.assertEqual(result["risk_label"], "High")
        self.assertTrue(any(finding["status"] == "contradicted" for finding in result["claim_findings"]))

    def test_source_grounded_faithful_answer_is_low(self):
        result = run_source(
            question=RIVERDALE_QUESTION,
            answer=RIVERDALE_FAITHFUL_ANSWER,
            source_text=RIVERDALE_SOURCE,
        )
        self.assertLessEqual(result["risk_score"], 20.0)
        self.assertEqual(result["risk_label"], "Low")
        self.assertEqual(result["metadata"]["contradicted_claim_count"], 0)

    def test_source_grounded_numeric_swap_still_high(self):
        """Guard against regressing the existing numeric-swap detection while adding entity checks."""
        result = run_source(
            question=RIVERDALE_QUESTION,
            answer=RIVERDALE_NUMERIC_SWAP_ANSWER,
            source_text=RIVERDALE_SOURCE,
        )
        self.assertGreaterEqual(result["risk_score"], 85.0)
        self.assertEqual(result["risk_label"], "High")

    def test_retrieval_grounded_entity_swap_is_high(self):
        result = run_retrieval(
            question=RIVERDALE_QUESTION,
            answer=RIVERDALE_ENTITY_SWAP_ANSWER,
            evidence_text=RIVERDALE_SOURCE,
        )
        self.assertGreaterEqual(result["risk_score"], 85.0)
        self.assertEqual(result["risk_label"], "High")

    def test_rag_grounded_entity_swap_is_high(self):
        result = run_rag(
            question=RIVERDALE_QUESTION,
            answer=RIVERDALE_ENTITY_SWAP_ANSWER,
            evidence_text=RIVERDALE_SOURCE,
        )
        self.assertGreaterEqual(result["risk_score"], 85.0)
        self.assertEqual(result["risk_label"], "High")

    def test_verification_workflow_entity_swap_is_high(self):
        result = run_verify(
            question=RIVERDALE_QUESTION,
            answer=RIVERDALE_ENTITY_SWAP_ANSWER,
            evidence_text=RIVERDALE_SOURCE,
        )
        self.assertGreaterEqual(result["risk_score"], 85.0)
        self.assertEqual(result["risk_label"], "High")


if __name__ == "__main__":
    unittest.main()
