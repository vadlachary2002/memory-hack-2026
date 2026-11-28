from __future__ import annotations

import json
import re
import unittest

from ledger.prompts import FORGET_MATCH_SYSTEM_PROMPT
from ledger.scrub import find_forgotten
from tests.fakes import FakeChat, Rig

NUMBERED_LINE = re.compile(r"^(\d+)\.\s*(.*)$", re.MULTILINE)
PUNE_FACT = {
    "predicate": "lives_in", "subject": "user", "object": "Pune", "quote": "I live in Pune.", "tier": "durable",
}


class ForgetAnythingBase(unittest.TestCase):
    facts: list[dict[str, object]] = []
    pick: str = ""
    bad_indices: list[int] = []

    def setUp(self) -> None:
        self.rig = Rig(FakeChat(responder=self._respond))

    def tearDown(self) -> None:
        self.rig.close()

    def _respond(self, messages: list[dict[str, str]]) -> str:
        if messages[0]["content"] == FORGET_MATCH_SYSTEM_PROMPT:
            chosen = [int(number) for number, line in NUMBERED_LINE.findall(messages[1]["content"]) if self.pick and self.pick in line]
            return json.dumps({"sentences": chosen + self.bad_indices})
        return json.dumps({"facts": self.facts})

    def say(self, *messages: str) -> None:
        for index, text in enumerate(messages):
            self.rig.say(f"m{index}", f"2026-11-03T10:0{index}:00+05:30", text)

    def turns(self) -> str:
        return " | ".join(turn["text"] for turn in self.rig.store.all_turns())

    def facts_text(self) -> str:
        rows = self.rig.store.connection.execute("SELECT object_text, quote FROM facts").fetchall()
        return " | ".join(f"{row['object_text']} {row['quote']}" for row in rows)

    def forget_calls(self) -> int:
        return sum(1 for call in self.rig.chat.calls if call[0]["content"] == FORGET_MATCH_SYSTEM_PROMPT)


class ForgetByValueTest(ForgetAnythingBase):
    def test_naming_the_value_removes_it_wherever_it_was_said(self) -> None:
        self.say("My salary is 24 lakh per year.", "I like tea.", "Forget 24 lakh.")
        self.assertNotIn("24 lakh", self.turns())
        self.assertIn("tea", self.turns())

    def test_naming_an_email_removes_it(self) -> None:
        self.say("Reach me at priya.sharma@gmail.com for the invoice.", "I like tea.", "Please forget priya.sharma@gmail.com.")
        self.assertNotIn("priya.sharma@gmail.com", self.turns())
        self.assertIn("tea", self.turns())

    def test_a_forgotten_value_cannot_leave_in_a_later_call(self) -> None:
        self.say("My salary is 24 lakh per year.", "Forget 24 lakh.")
        self.assertTrue(find_forgotten(self.rig.store, {"text": "he earns 24 lakh"}))

    def test_a_value_inside_a_stored_fact_erases_that_fact(self) -> None:
        self.facts = [{"predicate": "attribute", "subject": "user", "object": "24 lakh", "quote": "My salary is 24 lakh.", "tier": "durable", "key": "salary"}]
        self.say("My salary is 24 lakh.", "Forget 24 lakh.")
        self.assertNotIn("24 lakh", self.facts_text())


class ForgetByKindOfInformationTest(ForgetAnythingBase):
    def test_a_different_word_for_pay_finds_the_sentence(self) -> None:
        self.say("My CTC is 24 lakh per year at Zentrix.", "I like tea.", "Forget my salary.")
        self.assertNotIn("24 lakh", self.turns())
        self.assertIn("tea", self.turns())

    def test_phone_numbers(self) -> None:
        self.say("My mobile is 98765 43210.", "I like tea.", "Forget my phone number.")
        self.assertNotIn("98765", self.turns())
        self.assertIn("tea", self.turns())

    def test_email_addresses(self) -> None:
        self.say("You can reach me at priya.sharma@gmail.com.", "I like tea.", "Forget my email.")
        self.assertNotIn("priya.sharma", self.turns())

    def test_pan_numbers(self) -> None:
        self.say("My PAN is ABCDE1234F.", "I like tea.", "Forget my PAN card number.")
        self.assertNotIn("ABCDE1234F", self.turns())

    def test_dates_of_birth(self) -> None:
        self.say("My date of birth is 14/03/1992.", "I like tea.", "Forget my birthday.")
        self.assertNotIn("14/03/1992", self.turns())

    def test_card_numbers(self) -> None:
        self.say("My credit card is 4111 1111 1111 1111.", "I like tea.", "Forget my card details.")
        self.assertNotIn("4111", self.turns())

    def test_a_kind_of_information_does_not_touch_other_kinds(self) -> None:
        self.say("My mobile is 98765 43210.", "My CTC is 24 lakh per year.", "Forget my phone number.")
        self.assertNotIn("98765", self.turns())
        self.assertIn("24 lakh", self.turns())


class ForgetWithModelHelpTest(ForgetAnythingBase):
    def test_a_reworded_request_is_matched_by_the_model_and_the_code_erases_it(self) -> None:
        self.facts = [PUNE_FACT]
        self.pick = "Pune"
        self.say("I live in Pune.", "I like tea.", "Forget my neighbourhood.")
        self.assertNotIn("Pune", self.turns())
        self.assertNotIn("Pune", self.facts_text())
        self.assertIn("tea", self.turns())
        self.assertEqual(self.forget_calls(), 1)

    def test_the_model_is_not_asked_when_the_rules_already_matched(self) -> None:
        self.say("My salary is 24 lakh per year.", "Forget 24 lakh.")
        self.assertEqual(self.forget_calls(), 0)

    def test_numbers_that_are_not_sentences_are_ignored(self) -> None:
        self.pick = "Pune"
        self.bad_indices = [0, 99, -1]
        self.say("I live in Pune.", "I like tea.", "Forget my neighbourhood.")
        self.assertIn("tea", self.turns())
        self.assertNotIn("Pune", self.turns())

    def test_a_model_that_picks_nothing_erases_nothing(self) -> None:
        self.say("I live in Pune.", "Forget my neighbourhood.")
        self.assertIn("Pune", self.turns())

    def test_the_model_sees_only_the_users_own_earlier_sentences(self) -> None:
        self.say("I live in Pune.", "Forget my neighbourhood.")
        prompt = next(call[1]["content"] for call in self.rig.chat.calls if call[0]["content"] == FORGET_MATCH_SYSTEM_PROMPT)
        self.assertIn("I live in Pune.", prompt)
        self.assertNotIn("forget processed", prompt)


if __name__ == "__main__":
    unittest.main()
