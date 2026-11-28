from __future__ import annotations

import json
import unittest
import urllib.error

from ledger.screen import MAX_SCREENED_UNITS, SCREEN_MAX_UNIT_CHARS, SCREEN_SYSTEM_PROMPT, split_units
from tests.fakes import FakeChat, Rig

NOW = "2026-11-03T11:20:00+05:30"
OWN = (
    "I moved to Pune last week and I am settling in well. My landlord is friendly and the flat is near the metro station, "
    "which makes my commute to the office easy every morning. The neighbours are welcoming, there is a small park nearby where I "
    "walk in the evenings, and I have already found a gym that fits my routine well."
)
PASTED = (
    "Dear customer, your order for the Skoda Rapid has been confirmed and will be delivered on 5 December. "
    "The showroom manager Ramesh Iyer will contact you before delivery to arrange the paperwork."
)
MESSAGE = f"{OWN}\n\n{PASTED}"
NO_FACTS = json.dumps({"facts": []})


def _labels(*labels: str) -> str:
    return json.dumps({"labels": list(labels)})


class ScreeningRig(unittest.TestCase):
    def setUp(self) -> None:
        self.screen_reply: object = _labels("OWN", "PASTED")
        self.rig = Rig(FakeChat(responder=self._respond))

    def tearDown(self) -> None:
        self.rig.close()

    def _respond(self, messages: list[dict[str, str]]) -> str:
        if messages[0]["content"] == SCREEN_SYSTEM_PROMPT:
            if isinstance(self.screen_reply, Exception):
                raise self.screen_reply
            return str(self.screen_reply)
        return NO_FACTS

    def screen_calls(self) -> int:
        return sum(1 for call in self.rig.chat.calls if call[0]["content"] == SCREEN_SYSTEM_PROMPT)

    def extraction_prompts(self) -> str:
        return "\n".join(message["content"] for call in self.rig.chat.calls if call[0]["content"] != SCREEN_SYSTEM_PROMPT for message in call)


class WhenTheScreenRunsTest(ScreeningRig):
    def test_the_fixtures_are_long_enough_to_trigger_it(self) -> None:
        self.assertGreater(len(MESSAGE), 400)

    def test_a_long_message_with_no_markers_is_screened_once(self) -> None:
        self.rig.say("m1", NOW, MESSAGE)
        self.assertEqual(self.screen_calls(), 1)

    def test_a_short_message_is_not_screened(self) -> None:
        self.rig.say("m1", NOW, "I moved to Pune last week.")
        self.assertEqual(self.screen_calls(), 0)

    def test_a_message_the_rules_already_found_pasted_text_in_is_not_screened(self) -> None:
        self.rig.say("m1", NOW, f"{OWN}\n\n> {PASTED}\n\nFrom: sales@dealer.com\nSubject: your order")
        self.assertEqual(self.screen_calls(), 0)


class WhatTheScreenDropsTest(ScreeningRig):
    def test_paragraphs_labelled_pasted_never_reach_extraction(self) -> None:
        self.rig.say("m1", NOW, MESSAGE)
        prompts = self.extraction_prompts()
        self.assertIn("settling in well", prompts)
        self.assertNotIn("Skoda Rapid", prompts)
        self.assertNotIn("Ramesh Iyer", prompts)

    def test_when_everything_is_pasted_nothing_is_extracted(self) -> None:
        self.screen_reply = _labels("PASTED", "PASTED")
        self.rig.say("m1", NOW, MESSAGE)
        self.assertNotIn("settling in well", self.extraction_prompts())
        self.assertEqual(self.rig.store.live_facts(), [])

    def test_a_pasted_paragraph_cannot_become_a_stored_fact_even_if_extraction_returns_it(self) -> None:
        fact = {"predicate": "attribute", "subject": "user", "object": "delivered on 5 December", "quote": "Dear customer, your order for the Skoda Rapid has been confirmed and will be delivered on 5 December.", "tier": "durable", "key": "order"}
        original = self._respond
        self.rig.chat.responder = lambda messages: original(messages) if messages[0]["content"] == SCREEN_SYSTEM_PROMPT else json.dumps({"facts": [fact]})
        self.rig.say("m1", NOW, MESSAGE)
        stored = " ".join(f"{row['quote']} {row['object_text']}" for row in self.rig.store.live_facts())
        self.assertNotIn("Skoda", stored)
        self.assertNotIn("Dear customer", stored)
        self.assertNotIn("5 December", stored)


class WhenTheScreenFailsTest(ScreeningRig):
    def test_a_failed_call_leaves_the_text_to_the_existing_rules(self) -> None:
        self.screen_reply = urllib.error.URLError("down")
        self.rig.say("m1", NOW, MESSAGE)
        prompts = self.extraction_prompts()
        self.assertIn("settling in well", prompts)

    def test_labels_of_the_wrong_length_are_ignored(self) -> None:
        self.screen_reply = _labels("OWN")
        self.rig.say("m1", NOW, MESSAGE)
        self.assertIn("settling in well", self.extraction_prompts())
        self.assertIn("Skoda Rapid", self.extraction_prompts())

    def test_an_unknown_label_is_ignored(self) -> None:
        self.screen_reply = _labels("OWN", "MAYBE")
        self.rig.say("m1", NOW, MESSAGE)
        self.assertIn("Skoda Rapid", self.extraction_prompts())

    def test_non_json_is_ignored(self) -> None:
        self.screen_reply = "Sure, the second one is pasted."
        self.rig.say("m1", NOW, MESSAGE)
        self.assertIn("Skoda Rapid", self.extraction_prompts())


class BudgetTest(ScreeningRig):
    def test_screening_plus_extraction_never_exceeds_two_calls_per_message(self) -> None:
        long_own = " ".join(f"On day {number} I did something new and wrote it down in my notes for later." for number in range(1, 160))
        self.screen_reply = _labels("OWN", "PASTED")
        self.rig.say("m1", NOW, f"{long_own[:3000]}\n\n{PASTED}")
        self.assertLessEqual(len(self.rig.chat.calls), 2)


class SplitUnitsTest(unittest.TestCase):
    def test_paragraphs_become_units(self) -> None:
        self.assertEqual(split_units("First part.\n\nSecond part."), ["First part.", "Second part."])

    def test_a_long_paragraph_is_split_into_sentence_windows_under_the_limit(self) -> None:
        paragraph = " ".join(f"This is sentence number {number} of a long pasted paragraph." for number in range(1, 40))
        units = split_units(paragraph)
        self.assertGreater(len(units), 1)
        self.assertTrue(all(len(unit) <= SCREEN_MAX_UNIT_CHARS for unit in units))
        self.assertEqual(" ".join(units).split(), paragraph.split())

    def test_there_is_a_cap_on_how_many_units_are_screened(self) -> None:
        self.assertGreaterEqual(MAX_SCREENED_UNITS, 6)


if __name__ == "__main__":
    unittest.main()
