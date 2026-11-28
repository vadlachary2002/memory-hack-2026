from __future__ import annotations

import unittest

from ledger.answer import Answerer
from tests.fakes import FakeChat, Rig

NOW = "2026-11-03T21:15:00+05:30"
QUESTION = "What is my locker number?"
NOTHING_STORED = "I don't have that."
MAX_SENTENCES = 3


class AnswerRig(unittest.TestCase):
    def setUp(self) -> None:
        self.rig = Rig(FakeChat())
        self.rig.say("m1", NOW, "Btw my locker number is 214, I keep forgetting it.")
        self.fact_id = int(self.rig.store.live_facts()[0]["id"])

    def tearDown(self) -> None:
        self.rig.close()

    def ask(self, model_reply: str) -> dict[str, object]:
        self.rig.chat.responder = lambda messages: model_reply.format(id=self.fact_id)
        return Answerer(self.rig.store, self.rig.llm).answer(QUESTION)


class UsedMarkerTest(AnswerRig):
    def test_marker_on_the_same_line_is_stripped_and_still_counts_as_the_citation(self) -> None:
        result = self.ask("Your locker number is 214. USED: #{id}")
        self.assertEqual(result["answer"], "Your locker number is 214.")
        self.assertEqual([item["message_id"] for item in result["evidence"]], ["m1"])

    def test_marker_on_its_own_line_is_stripped(self) -> None:
        result = self.ask("Your locker number is 214.\nUSED: #{id}")
        self.assertEqual(result["answer"], "Your locker number is 214.")

    def test_bracketed_marker_in_the_middle_is_stripped_whole(self) -> None:
        result = self.ask("Your locker number is 214 (USED: #{id}) as you said.")
        self.assertEqual(result["answer"], "Your locker number is 214 as you said.")

    def test_marker_without_hash_signs_is_stripped(self) -> None:
        result = self.ask("It is 214. USED: {id}")
        self.assertEqual(result["answer"], "It is 214.")

    def test_answer_that_is_only_a_marker_becomes_i_dont_have_that(self) -> None:
        result = self.ask("USED: #{id}")
        self.assertEqual(result["answer"], NOTHING_STORED)
        self.assertEqual(result["evidence"], [])

    def test_unknown_reply_keeps_its_wording_and_loses_the_marker(self) -> None:
        result = self.ask("I don't know. USED: none")
        self.assertEqual(result["answer"], "I don't know.")
        self.assertEqual(result["evidence"], [])

    def test_ordinary_words_that_contain_used_are_not_touched(self) -> None:
        result = self.ask("The locker is well used. Number 214. USED: #{id}")
        self.assertEqual(result["answer"], "The locker is well used. Number 214.")


class AnswerLengthTest(AnswerRig):
    def test_answers_are_cut_to_three_sentences(self) -> None:
        result = self.ask("One is 214. Two is next to it. Three is the key. Four is extra. Five is more. USED: #{id}")
        self.assertEqual(result["answer"], "One is 214. Two is next to it. Three is the key.")

    def test_short_answers_are_left_alone(self) -> None:
        result = self.ask("It is 214. Two sentences only. USED: #{id}")
        self.assertEqual(result["answer"], "It is 214. Two sentences only.")


if __name__ == "__main__":
    unittest.main()
