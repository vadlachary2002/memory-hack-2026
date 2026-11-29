from __future__ import annotations

import unittest

from ledger.answer import FORGOTTEN_ANSWER, Answerer
from ledger.scrub import register_forgotten
from tests.fakes import FakeChat, Rig

ENGAGEMENT = "My cousin Priya's engagement is on Saturday, 14th November in Jaipur."
FLIGHT = "Booked my flight for Jaipur, IndiGo 6E 2134 on Friday 13th Nov."


class AnswerEvidenceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rig = Rig(FakeChat(responder=lambda messages: '{"facts": []}'))
        self.addCleanup(self.rig.close)
        self.rig.say("m1", "2026-11-02T08:40:00+05:30", ENGAGEMENT)
        self.rig.say("m2", "2026-11-03T10:00:00+05:30", FLIGHT)

    def ask(self, question: str, reply: str) -> dict[str, object]:
        self.rig.chat.responder = lambda messages: reply
        return Answerer(self.rig.store, self.rig.llm).answer(question)

    def test_facts_named_in_the_answer_are_cited_too(self) -> None:
        flight_id = next(int(fact["id"]) for fact in self.rig.store.live_facts() if "6E" in fact["quote"])
        result = self.ask("What flight am I taking for the engagement?", f"IndiGo 6E 2134 on Friday 13th Nov, for Jaipur. USED: #{flight_id}")
        self.assertEqual({item["message_id"] for item in result["evidence"]}, {"m1", "m2"})

    def test_a_forgotten_topic_says_so_and_cites_the_forget_request(self) -> None:
        session_id = self.rig.store.begin_session("m3", "2026-11-03T11:00:00+05:30")
        request_turn = self.rig.store.add_turn(session_id, 0, "user", "Forget the Zentrix offer.")
        self.rig.store.log_deletion({"fact_ids": [], "entity_ids": [], "session_id": session_id}, request_turn, {})
        register_forgotten(self.rig.store, {"zentrix"}, set(), [])
        result = self.ask("Which company was it, Zentrix or someone else?", "I don't know.")
        self.assertEqual(result["answer"], FORGOTTEN_ANSWER)
        self.assertEqual([item["message_id"] for item in result["evidence"]], ["m3"])


if __name__ == "__main__":
    unittest.main()
