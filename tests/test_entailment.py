"""Offline NLI integration checks. No weights or model downloads required."""

import unittest
from unittest.mock import MagicMock, patch

from detectors.entailment import backend_metadata, predict
from detectors.retrieval_check import run_retrieval_check
from retrieval.search import citation_passages, classify_grounding


NEUTRAL = dict(neutral=.98, contradiction=.01, entailment=.01)
ENTAILS = dict(neutral=.01, contradiction=.01, entailment=.98)
CLAIM = "The center hosts workshops."


def hits(count):
    return [dict(chunk_id=str(i), text=f"The center hosts workshops on topic {i}.",
                 score=.85 - .01 * i) for i in range(count)]


class EntailmentTests(unittest.TestCase):
    @patch("detectors.entailment.get_model")
    def test_individual_token_limits_preserve_order(self, load):
        tokenizer, model = MagicMock(), MagicMock()
        tokenizer.model_max_length = 512
        tokenizer.return_value = {"input_ids": [[2, 4], [0] * 513, [3, 5, 6]]}
        tokenizer.pad.return_value = {"input_ids": [[2, 4, 0], [3, 5, 6]]}
        model.return_value.logits.softmax.return_value.tolist.return_value = [
            [.01, .98, .01], [.01, .01, .98],
        ]
        load.return_value = tokenizer, model, ["contradiction", "neutral", "entailment"]
        with patch.dict("sys.modules", {"torch": MagicMock()}):
            self.assertEqual(predict(["a", "b", "c"], "h"), [NEUTRAL, None, ENTAILS])
        self.assertEqual(tokenizer.pad.call_args.args[0], [{"input_ids": [2, 4]}, {"input_ids": [3, 5, 6]}])
        self.assertFalse(tokenizer.call_args.kwargs["truncation"])

    @patch("detectors.entailment.predict")
    def test_neutral_cannot_be_bypassed_by_unchecked_tail_or_weak_bundle(self, infer):
        infer.side_effect = [[NEUTRAL] * 6, [dict(neutral=.6, contradiction=.1, entailment=.3)]]
        outcome = classify_grounding(CLAIM, hits(6))
        self.assertEqual(outcome["status"], "insufficient evidence")
        self.assertTrue(all(hit.get("nli") for hit in outcome["assessed_hits"]))

    @patch("detectors.entailment.predict")
    def test_single_entailing_hit_outweighs_lexical_neighbor(self, infer):
        infer.return_value = [dict(neutral=.55, contradiction=.1, entailment=.35), ENTAILS]
        outcome = classify_grounding(CLAIM, hits(2))
        self.assertEqual(outcome["best_hit"]["chunk_id"], "1")
        self.assertEqual(len(outcome["supporting_hits"]), 1)
        infer.assert_called_once()

    @patch("detectors.entailment.predict")
    def test_all_contributors_to_aggregate_are_cited(self, infer):
        infer.side_effect = [[NEUTRAL] * 5, [ENTAILS]]
        outcome = classify_grounding(CLAIM, hits(5))
        self.assertEqual(outcome["status"], "supported")
        self.assertEqual([h["chunk_id"] for h in outcome["supporting_hits"]], ["0", "1", "2", "3"])
        originals = citation_passages(outcome["best_hit"], outcome["assessed_hits"])
        self.assertEqual(originals, outcome["supporting_hits"])

    @patch("detectors.entailment.backend_name", return_value="mock@revision")
    @patch("detectors.entailment.predict")
    def test_incomplete_check_abstains_and_resets_at_method_boundary(self, infer, _name):
        infer.return_value = [None]
        def run():
            return run_retrieval_check(question="", answer=CLAIM, evidence_text=CLAIM,
                                       preferred_backend="tfidf")
        skipped = run()
        self.assertEqual(skipped["metadata"]["nli_coverage"], {"checked": 0, "unchecked": 1})
        self.assertEqual(skipped["metadata"]["calibration"], "incomplete_coverage")
        self.assertEqual(skipped["claim_findings"][0]["status"], "insufficient evidence")
        self.assertNotIn("nli_coverage", backend_metadata())
        infer.return_value = [ENTAILS]
        checked = run()
        self.assertEqual(checked["metadata"]["nli_coverage"], {"checked": 1, "unchecked": 0})
        self.assertEqual(checked["metadata"]["nli_backend"], "mock@revision")


if __name__ == "__main__":
    unittest.main()
