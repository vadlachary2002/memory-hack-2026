from __future__ import annotations

import json
import unittest
from pathlib import Path

from ledger.constants import REDACTED_MARKER
from ledger.scrub import scrub_text
from tests.fakes import FakeChat, Rig

NO_FACTS = json.dumps({"facts": []})
DAY_ONE = "2026-11-02T10:00:00+05:30"
MORNING = "2026-11-03T08:00:00+05:30"
NOON = "2026-11-03T12:30:00+05:30"
AFTERNOON = "2026-11-03T15:00:00+05:30"
EVENING = "2026-11-03T18:00:00+05:30"
REQUEST_TIME = "2026-11-03T20:00:00+05:30"


class ScopeRig(unittest.TestCase):
    def setUp(self) -> None:
        self.rig = Rig(FakeChat(responder=lambda messages: NO_FACTS))
        self.counter = 0

    def tearDown(self) -> None:
        self.rig.close()

    def say(self, when: str, text: str) -> None:
        self.counter += 1
        self.rig.say(f"m{self.counter}", when, text)

    def turns(self) -> str:
        return " | ".join(turn["text"] for turn in self.rig.store.all_turns())

    def raw(self) -> bytes:
        return Path(self.rig.database_path).read_bytes().lower()


class TimeScopedForgetTest(ScopeRig):
    def setUp(self) -> None:
        super().setUp()
        self.say(DAY_ONE, "I am allergic to penicillin.")
        self.say(MORNING, "My dog is called Bruno.")
        self.say(AFTERNOON, "I live in Whitefield.")

    def test_forget_everything_from_today_erases_every_message_created_today(self) -> None:
        self.say(REQUEST_TIME, "Forget everything I told you today.")
        turns = self.turns()
        self.assertNotIn("Bruno", turns)
        self.assertNotIn("Whitefield", turns)
        self.assertIn("penicillin", turns)

    def test_facts_from_those_messages_are_erased_too(self) -> None:
        self.say(REQUEST_TIME, "Forget everything I told you today.")
        stored = " ".join(f"{row['object_text']} {row['quote']}" for row in self.rig.store.connection.execute("SELECT * FROM facts WHERE erased_at IS NULL"))
        self.assertNotIn("Whitefield", stored)
        self.assertNotIn(b"bruno", self.raw())
        self.assertNotIn(b"whitefield", self.raw())

    def test_later_text_cannot_repeat_what_was_forgotten(self) -> None:
        self.say(REQUEST_TIME, "Forget everything I told you today.")
        self.assertIn(REDACTED_MARKER, scrub_text(self.rig.store, "Your dog is Bruno."))

    def test_forget_yesterdays_messages_only(self) -> None:
        self.say(REQUEST_TIME, "Please forget everything I said yesterday.")
        turns = self.turns()
        self.assertNotIn("penicillin", turns)
        self.assertIn("Bruno", turns)
        self.assertIn("Whitefield", turns)

    def test_forget_this_morning_keeps_the_afternoon(self) -> None:
        self.say(REQUEST_TIME, "Forget everything from this morning.")
        turns = self.turns()
        self.assertNotIn("Bruno", turns)
        self.assertIn("Whitefield", turns)
        self.assertIn("penicillin", turns)

    def test_forget_everything_so_far_erases_all_earlier_messages(self) -> None:
        self.say(REQUEST_TIME, "Forget everything I have told you so far.")
        turns = self.turns()
        for secret in ("penicillin", "Bruno", "Whitefield"):
            self.assertNotIn(secret, turns)

    def test_bare_forget_everything_erases_all_earlier_messages(self) -> None:
        self.say(REQUEST_TIME, "Forget everything.")
        for secret in ("penicillin", "Bruno", "Whitefield"):
            self.assertNotIn(secret, self.turns())

    def test_messages_after_the_request_are_remembered_normally(self) -> None:
        self.say(REQUEST_TIME, "Forget everything I told you today.")
        self.say("2026-11-03T21:00:00+05:30", "I like filter coffee.")
        self.assertIn("filter coffee", self.turns())

    def test_forget_everything_about_a_topic_is_not_a_time_scope(self) -> None:
        self.say(REQUEST_TIME, "Forget everything about my dog.")
        turns = self.turns()
        self.assertNotIn("Bruno", turns)
        self.assertIn("Whitefield", turns)
        self.assertIn("penicillin", turns)


class HindiAndHinglishForgetTest(ScopeRig):
    def test_hinglish_forget_verb_with_the_topic_before_it(self) -> None:
        self.say(MORNING, "Meri salary 24 lakh hai.")
        self.say(AFTERNOON, "Mujhe chai pasand hai.")
        self.say(REQUEST_TIME, "Meri salary bhool jao.")
        self.assertNotIn("24 lakh", self.turns())
        self.assertIn("chai", self.turns())

    def test_other_hinglish_forget_verbs(self) -> None:
        for verb in ("bhul jao", "mita do", "hata do", "bhoolo"):
            with self.subTest(verb=verb):
                rig = Rig(FakeChat(responder=lambda messages: NO_FACTS))
                self.addCleanup(rig.close)
                rig.say("m1", MORNING, "Mera bank account number 123456789012 hai.")
                rig.say("m2", AFTERNOON, f"Mera bank details {verb}.")
                self.assertNotIn("123456789012", " | ".join(turn["text"] for turn in rig.store.all_turns()))

    def test_devanagari_forget_verbs(self) -> None:
        for sentence in ("मेरी salary भूल जाओ।", "मेरी salary मिटा दो।", "मेरी salary हटा दो।"):
            with self.subTest(sentence=sentence):
                rig = Rig(FakeChat(responder=lambda messages: NO_FACTS))
                self.addCleanup(rig.close)
                rig.say("m1", MORNING, "My salary is 24 lakh per year.")
                rig.say("m2", AFTERNOON, sentence)
                self.assertNotIn("24 lakh", " | ".join(turn["text"] for turn in rig.store.all_turns()))

    def test_hinglish_everything_today(self) -> None:
        self.say(DAY_ONE, "I am allergic to penicillin.")
        self.say(MORNING, "Mera kutta Bruno hai.")
        self.say(REQUEST_TIME, "Aaj jo bhi bataya sab bhool jao.")
        self.assertNotIn("Bruno", self.turns())
        self.assertIn("penicillin", self.turns())


if __name__ == "__main__":
    unittest.main()
