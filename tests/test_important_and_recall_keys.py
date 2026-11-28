from __future__ import annotations

import json
import unittest
import urllib.error

from ledger.constants import AttrKind, Domain, Predicate, Tier
from ledger.extractor import CandidateFact
from ledger.query import parse_question
from ledger.recall import Recaller
from tests.fakes import FakeChat, Rig

DAY_ONE = "2026-11-02T06:10:00+05:30"
DAY_TWO = "2026-11-02T08:40:00+05:30"
LOCKER = "Btw my locker number is 214, I keep forgetting it."
FAMILY = "This one is really really important, the whole family will be there and Mom will never forgive me if I miss it."


def _important(object_text: str, quote: str) -> dict[str, object]:
    return {"predicate": "attribute", "subject": "user", "object": object_text, "quote": quote, "tier": "durable", "kind": "important"}


def _model_down(messages: list[dict[str, str]]) -> str:
    raise urllib.error.URLError("down")


class ImportantFactsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rig = Rig(FakeChat())

    def tearDown(self) -> None:
        self.rig.close()

    def live_quotes(self) -> list[str]:
        return [fact["quote"] for fact in self.rig.store.live_facts()]

    def test_two_important_facts_from_the_model_both_stay_live(self) -> None:
        replies = iter([json.dumps({"facts": [_important("locker number is 214", LOCKER)]}), json.dumps({"facts": [_important("family will be there", FAMILY)]})])
        self.rig.chat.responder = lambda messages: next(replies)
        self.rig.say("m1", DAY_ONE, f"Morning! {LOCKER}")
        self.rig.say("m2", DAY_TWO, FAMILY)
        self.assertIn(LOCKER, self.live_quotes())
        self.assertIn(FAMILY, self.live_quotes())

    def test_two_important_facts_from_the_rule_based_path_both_stay_live(self) -> None:
        self.rig.chat.responder = _model_down
        self.rig.say("m1", DAY_ONE, f"Morning! {LOCKER}")
        self.rig.say("m2", DAY_TWO, FAMILY)
        quotes = " | ".join(self.live_quotes())
        self.assertIn("locker number is 214", quotes)
        self.assertIn("whole family will be there", quotes)

    def test_the_same_important_statement_repeated_is_not_duplicated(self) -> None:
        self.rig.chat.responder = _model_down
        self.rig.say("m1", DAY_ONE, FAMILY)
        self.rig.say("m2", DAY_TWO, FAMILY)
        self.assertEqual(sum("whole family will be there" in quote for quote in self.live_quotes()), 1)


class RecallMatchesWordsInTheFactKeyTest(unittest.TestCase):
    def test_a_fact_whose_key_names_the_topic_is_recalled_even_if_its_text_does_not(self) -> None:
        rig = Rig(FakeChat())
        self.addCleanup(rig.close)
        session_id = rig.store.begin_session("m1", DAY_ONE)
        turn_id = rig.store.add_turn(session_id, 0, "user", "IndiGo 6E 2134, Friday 13th Nov, 6:15 pm from BLR.")
        rig.ingestor.fact_writer.write(
            [CandidateFact(
                predicate=Predicate.ATTRIBUTE, object_text="IndiGo 6E 2134, Friday 13th Nov, 6:15 pm from BLR",
                quote="IndiGo 6E 2134, Friday 13th Nov, 6:15 pm from BLR.", domains=[Domain.TRAVEL], tier=Tier.DURABLE,
                attr_kind=None, attr_key="jaipur_flight_details",
            )],
            turn_id, session_id,
        )
        plan = parse_question("What flight am I taking?", rig.store)
        recalled = Recaller(rig.store).recall(plan, 3000)
        self.assertTrue(any("6E 2134" in fact.row["quote"] for fact in recalled.facts), recalled.lines)


if __name__ == "__main__":
    unittest.main()
