"""Minimal pairs for the local relation rules, independent of model availability."""
import unittest

from utils.grounding_utils import assess_claim_evidence, reliable_cues
from utils.relations import compare_relations


class RelationTests(unittest.TestCase):
    def test_swaps_override_high_similarity(self):
        examples = [
            ("Maya Patel hired Lee.", "Lee hired Maya Patel."),
            ("The Falcons defeated the Owls.", "The Owls defeated the Falcons."),
            ("Finn sent the contract to Ali.", "Ali sent the contract to Finn."),
            ("Jane sold the boat to Lara.", "Lara sold the boat to Jane."),
            ("Luna owns Cedar.", "Luna is owned by Cedar."),
            ("Rita won the competition.", "Nora won the competition."),
            ("Blue acquired Jade.", "Amber acquired Jade."),
            ("The expo took place in Paris.", "The expo took place in Madrid."),
            ("Toronto is the capital of Canada.", "Ottawa is the capital city of Canada."),
            ("The capital of Mexico is Lima.", "Mexico City is the capital of Mexico."),
            ("The bus stops on Sunday.", "The bus stops on Saturday."),
            ("The workshop opens Friday morning.", "The workshop opens Tuesday morning."),
            ("The park is north of the lake.", "The park is south of the lake."),
            ("The ring is outside the bag.", "The ring is inside the bag."),
            ("The red seat costs less than the blue seat.", "The red seat costs more than the blue seat."),
            ("The election was put off.", "The election went ahead as planned."),
            ("The ferry arrived on time.", "The ferry arrived behind schedule."),
            ("Accuracy improved.", "Accuracy fell slightly."),
            ("Pollution worsened.", "Pollution levels fell."),
        ]
        for claim, source in examples:
            with self.subTest(claim=claim, source=source):
                assessment = assess_claim_evidence(claim, source, semantic_score=0.99)
                self.assertEqual(assessment["status"], "contradicted")
                self.assertTrue(assessment["decisive_contradiction"])
                self.assertTrue(reliable_cues(claim, source))

    def test_preserve_equivalent_relations(self):
        examples = [
            ("Sam was hired by Eva.", "Eva hired Sam."),
            ("The park is east of the school.", "The school is west of the park."),
            ("The blue seat costs less than the red seat.", "The red seat costs more than the blue seat."),
            ("The vote was postponed.", "The ballot was put off."),
            ("The plant shut down.", "The factory closed."),
            ("The audience applauded.", "The crowd clapped."),
            ("Guests pay nothing to enter.", "Entry is free."),
            ("Contamination improved.", "Inspectors reported that contamination levels fell."),
            ("Latency worsened.", "Latency increased by 40 milliseconds."),
            ("Lisbon is the capital of Portugal.", "The capital city of Portugal is Lisbon."),
        ]
        for claim, source in examples:
            with self.subTest(claim=claim, source=source):
                self.assertEqual(reliable_cues(claim, source), [])
                self.assertEqual(assess_claim_evidence(claim, source)["status"], "supported")

    def test_abstain_on_changed_context_or_ambiguous_slots(self):
        examples = [
            ("The museum opens Monday.", "The palace opens Tuesday."),
            ("The concert is on Friday.", "The concert is on Thursday and Friday."),
            ("Nora met Kira.", "Kira met Nora."),
            ("Nora hired Kira in 2021.", "Kira hired Nora in 2022."),
            ("Chen received the award.", "Laura Chen received the award."),
            ("Growth rose in autumn.", "Costs fell in spring."),
            ("The concert was not delayed.", "The concert was postponed."),
            ("The plant needs water.", "The factory needs water."),
            ("Entry is free.", "Entry is free for children."),
            ("The permit costs $5.", "The permit costs $50."),
            ("The park is inside the city.", "The city is outside the park."),
            ("Lara hired Noor.", "Noor hired Lara. Lara later hired Noor."),
        ]
        for claim, source in examples:
            with self.subTest(claim=claim, source=source):
                self.assertEqual(compare_relations(claim, source), (None, False))


if __name__ == "__main__":
    unittest.main()
