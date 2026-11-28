from __future__ import annotations

import json
import unittest

from ledger.scrub import find_forgotten
from tests.fakes import FakeChat, Rig

API_KEY = "sk-" + "live-" + "9fA3kQ7xLm2ZpR8vTb4NcY6wHd1J"
ACCOUNT = "50100234567891"
IFSC = "HDFC0001234"
NO_FACTS = json.dumps({"facts": []})


class ForgetRedactsRawTurnsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rig = Rig(FakeChat(responder=lambda messages: NO_FACTS))

    def tearDown(self) -> None:
        self.rig.close()

    def _turn_text(self) -> str:
        return " | ".join(turn["text"] for turn in self.rig.store.all_turns())

    def _say(self, *messages: str) -> None:
        for index, text in enumerate(messages):
            self.rig.say(f"m{index}", f"2026-11-03T10:0{index}:00+05:30", text)

    def test_forget_that_removes_an_api_key_that_never_became_a_fact(self) -> None:
        self._say(f"My OpenAI API key is {API_KEY}, I use it for the side project.", "Forget that.")
        self.assertNotIn(API_KEY, self._turn_text())

    def test_forget_by_name_removes_the_sentence_holding_the_key(self) -> None:
        self._say(f"For the deploy the Stripe secret key is {API_KEY}.", "Please forget the Stripe secret key.")
        self.assertNotIn(API_KEY, self._turn_text())

    def test_forget_that_removes_bank_details_that_the_gate_kept_out_of_facts(self) -> None:
        self._say(f"My bank account number is {ACCOUNT} and the IFSC is {IFSC}.", "Forget that, delete my bank details.")
        text = self._turn_text()
        self.assertNotIn(ACCOUNT, text)
        self.assertNotIn(IFSC, text)

    def test_forget_by_topic_removes_account_numbers_in_the_previous_message(self) -> None:
        self._say(f"Salary gets credited to account {ACCOUNT}, IFSC {IFSC}. Also I like filter coffee.", "Forget my bank account details.")
        text = self._turn_text()
        self.assertNotIn(ACCOUNT, text)
        self.assertNotIn(IFSC, text)
        self.assertIn("filter coffee", text)

    def test_a_secret_from_an_earlier_message_is_found_by_topic(self) -> None:
        self._say(f"The Stripe secret key is {API_KEY}.", "I like filter coffee.", "Forget the Stripe secret key.")
        text = self._turn_text()
        self.assertNotIn(API_KEY, text)
        self.assertIn("filter coffee", text)

    def test_other_secrets_that_were_not_asked_about_are_kept(self) -> None:
        self._say(f"The Stripe secret key is {API_KEY}.", f"My bank account number is {ACCOUNT}.", "I like tea.", "Forget the Stripe secret key.")
        text = self._turn_text()
        self.assertNotIn(API_KEY, text)
        self.assertIn(ACCOUNT, text)

    def test_forgotten_secrets_cannot_leave_in_a_later_call(self) -> None:
        self._say(f"My OpenAI API key is {API_KEY}.", "Forget that.")
        self.assertTrue(find_forgotten(self.rig.store, {"text": f"the key is {API_KEY}"}))
        self.assertTrue(find_forgotten(self.rig.store, {"text": f"account {ACCOUNT}"}) is False)

    def test_forgotten_bank_details_cannot_leave_in_a_later_call(self) -> None:
        self._say(f"My bank account number is {ACCOUNT} and the IFSC is {IFSC}.", "Forget that, delete my bank details.")
        self.assertTrue(find_forgotten(self.rig.store, {"text": f"pay into {ACCOUNT}"}))
        self.assertTrue(find_forgotten(self.rig.store, {"text": f"ifsc {IFSC}"}))

    def test_a_forget_with_nothing_secret_to_remove_leaves_ordinary_text_alone(self) -> None:
        self._say("I like filter coffee.", "Forget my salary.")
        self.assertIn("filter coffee", self._turn_text())


if __name__ == "__main__":
    unittest.main()
