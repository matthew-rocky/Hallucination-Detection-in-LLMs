"""Independent checks for signal scope, attribution, and incomplete inputs."""

import json
import unittest
from unittest.mock import Mock, patch

from detectors.signal import SignalConfig, run_signal_detector
from detectors.signal.backend import _prepare_model_inputs
from methods.internal_check import run_internal
from methods.sep_check import run_sep
from utils.simple_fact_utils import check_simple_fact, simple_fact_plurality


QUESTION = "What is the capital of Canada?"
UNAVAILABLE = {"backend_available": False, "backend_error": "provider failed /private/model"}
READY = {
    "backend_available": True, "backend_status": "available", "backend_status_label": "active",
    "device": "cpu", "torch_version": "test", "transformers_version": "test",
    "local_files_only": True, "python_executable": "/private/python",
}
RECORD = {
    "features": {
        "mean_negative_log_prob": 0.5, "token_log_prob_std": 0.01,
        "entropy_mean": 0.05, "entropy_std": 0.01, "mean_token_probability": 0.93,
        "top2_margin_mean": 0.9, "num_answer_tokens": 8.0, "selected_layers": [1],
        "hidden_norm_mean": 1.0, "hidden_norm_var": 0.01, "hidden_drift_mean": 0.01,
        "layer_centroid_dispersion": 0.05,
    },
}


class SignalScopeTests(unittest.TestCase):
    def test_only_complete_assertions_are_checked(self):
        for answer in (
            "Ottawa is in Europe.", "Ottawa is the capital of Canada. It is in Brazil.",
            "Ottawa is not only the capital of Canada but also a large city.",
            "Toronto is not the capital of Canada.", "Maybe Ottawa.", "I don't know.",
        ):
            self.assertIsNone(check_simple_fact(QUESTION, answer), answer)
        self.assertIsNone(check_simple_fact("What is the capital of Canada and its population?", "Ottawa"))
        self.assertIsNone(check_simple_fact("What is the largest planet in a different galaxy?", "Jupiter"))

    def test_negation_is_preserved_in_votes(self):
        vote = simple_fact_plurality(QUESTION, ["Ottawa isn't the capital of Canada.", "Ottawa", "Ottawa"])
        self.assertTrue(vote["majority_disagrees_with_main"])
        self.assertFalse(vote["main_matches_canonical"])

    def test_no_low_risk_override_for_denial_or_additional_claims(self):
        for status in (UNAVAILABLE, READY):
            with patch("detectors.signal.get_signal_status", return_value=status), patch(
                "detectors.signal._extract_features", return_value=RECORD
            ):
                for runner in (run_internal, run_sep):
                    for answer in ("Ottawa isn't the capital of Canada.", "Canada's capital is not Ottawa."):
                        result = runner(question=QUESTION, answer=answer)
                        self.assertEqual(result["risk_label"], "High")
                        self.assertEqual(result["claim_findings"][0]["status"], "high_risk")
                    mixed = runner(question=QUESTION, answer="Ottawa is the capital of Canada. It is in Brazil.")
                    self.assertTrue(mixed["metadata"]["incomplete_fact_coverage"])
                    self.assertGreaterEqual(mixed["score"], 0.50)

    def test_single_answer_sep_never_reports_consensus(self):
        for status in (UNAVAILABLE, READY):
            with patch("detectors.signal.get_signal_status", return_value=status), patch(
                "detectors.signal._extract_features", return_value=RECORD
            ):
                result = run_sep(question=QUESTION, answer="Ottawa")
                self.assertFalse(result["metadata"]["sample_agreement_available"])
                self.assertEqual(result["metadata"]["alternative_count"], 0)
                self.assertNotIn("semantic_consensus_score", result["metadata"])
                self.assertNotIn("Cross-sample feature variance", str(result["sub_signals"]))
                self.assertNotIn("consensus", str(result["sub_signals"]).lower())
                self.assertNotIn("/private", json.dumps(result))

    @patch("detectors.signal.get_signal_status", return_value=READY)
    @patch("detectors.signal._extract_features", side_effect=RuntimeError("secret from /private/model"))
    def test_errors_are_sanitized(self, *_):
        result = run_signal_detector(
            question=QUESTION, answer="Ottawa", mode="sep_lite", method_name="test",
            config=SignalConfig(model_name="/private/model"),
        )
        self.assertNotIn("/private", json.dumps(result))
        self.assertNotIn("secret", json.dumps(result))
        self.assertTrue(result["metadata"]["fallback_mode"])

    def test_token_limits_reserve_a_prompt_position(self):
        tokenizer = Mock()
        tokenizer.encode.side_effect = [[1, 2, 3], [4, 5, 6, 7, 8]]
        prompt, answer, coverage = _prepare_model_inputs(
            tokenizer, QUESTION, "Ottawa", SignalConfig(max_total_tokens=4, max_answer_tokens=4)
        )
        self.assertEqual(prompt, [3])
        self.assertEqual(answer, [4, 5, 6])
        self.assertEqual(coverage["answer_tokens_truncated"], 2)
        self.assertEqual(coverage["prompt_tokens_truncated"], 2)

    @patch("detectors.signal.get_signal_status", return_value=READY)
    def test_truncation_is_reported_and_single_pass_reused(self, _):
        coverage = {"answer_tokens_truncated": 17, "prompt_tokens_truncated": 3, "answer_tokens_scored": 8}
        with patch("detectors.signal._extract_features", return_value={**RECORD, "token_coverage": coverage}) as mock:
            result = run_internal(question=QUESTION, answer="Ottawa")
        mock.assert_called_once()
        self.assertEqual(result["metadata"]["token_coverage"], coverage)
        self.assertIn("17 answer tokens", result["explanation"])
        self.assertNotEqual(result["risk_label"], "Low")
