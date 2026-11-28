from __future__ import annotations

import json
import re
import unittest
import urllib.error
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ledger.constants import REDACTED_MARKER
from ledger.prompts import FORGET_MATCH_SYSTEM_PROMPT
from ledger.scrub import scrub_text
from tests.fakes import FakeChat, Rig

STORED_TABLES = ("turns", "facts", "entities", "deletions")
JOURNAL_SUFFIX = "-journal"
NO_FACTS_REPLY = '{"facts": []}'
NUMBERED_LINE = re.compile(r"^(\d+)\.\s*(.*)$", re.MULTILINE)
UNRELATED_TEXT = "I like jazz."
BOTTLE_TEXT = "I named my water bottle Bruno."
FIRST_MINUTE = 0


@dataclass(frozen=True)
class Scenario:
    name: str
    setup: list[str]
    forget: str
    forbidden: list[str]
    survivors: list[str] = field(default_factory=lambda: ["jazz"])
    redacts_forbidden_in_later_text: bool = True
    works_without_model: bool = False


OBJECT_SCENARIOS = [
    Scenario("bottle name", [BOTTLE_TEXT, UNRELATED_TEXT], "Forget the name of my water bottle.", ["Bruno"]),
    Scenario("previous company", ["I used to work at Initech before this job.", "I work at Ledgerly now."], "Forget my previous company name.", ["Initech"], ["Ledgerly"]),
    Scenario("ex partner", ["My ex Meera and I broke up last year.", "My girlfriend is Kavya."], "Forget my ex.", ["Meera"], ["Kavya"]),
    Scenario("everything about a person", ["My friend Rohan is allergic to peanuts.", UNRELATED_TEXT], "Forget everything about Rohan.", ["Rohan", "peanuts"]),
    Scenario("bank details", ["My bank is Axis Bank.", "My account number is 123456789012.", UNRELATED_TEXT], "Forget my bank details.", ["Axis", "123456789012"], works_without_model=True),
    Scenario("dog", ["I adopted a dog named Biscuit.", UNRELATED_TEXT], "Forget my dog.", ["Biscuit"]),
    Scenario("cat everything", ["I have a cat called Mochi.", UNRELATED_TEXT], "Delete everything about my cat.", ["Mochi"]),
    Scenario("car", ["My car is a blue Skoda called Betsy.", UNRELATED_TEXT], "Forget my car.", ["Betsy", "Skoda"]),
    Scenario("gift idea", ["I'm thinking of buying Priya a silver photo frame.", UNRELATED_TEXT], "Forget the gift idea.", ["photo frame"], redacts_forbidden_in_later_text=False),
    Scenario("named project", ["I'm building an agent called Atlas at work.", UNRELATED_TEXT], "Forget Atlas.", ["Atlas"], works_without_model=True),
    Scenario("allergy", ["I'm allergic to penicillin.", UNRELATED_TEXT], "Forget my allergy.", ["penicillin"]),
    Scenario("home", ["I live in Whitefield.", UNRELATED_TEXT], "Forget where I live.", ["Whitefield"]),
    Scenario("appointment", ["Dentist appointment is Friday at 6 pm with Dr. Shah.", UNRELATED_TEXT], "Forget my dentist appointment.", ["Shah"]),
    Scenario("boss by role", ["My manager is Nikhil.", UNRELATED_TEXT], "Forget my boss.", ["Nikhil"]),
    Scenario("sister by role", ["My sister's name is Anya.", UNRELATED_TEXT], "Forget my sister.", ["Anya"]),
    Scenario("mother by role", ["My mother is Sunita and she lives in Jaipur.", UNRELATED_TEXT], "Forget my mom.", ["Sunita"]),
    Scenario("therapist", ["My therapist is Dr. Rao.", UNRELATED_TEXT], "Please erase my therapist's name.", ["Rao"]),
    Scenario("same message pronoun", [], "My sister's name is Anya. Actually forget that.", ["Anya"], []),
    Scenario("previous sentence", [UNRELATED_TEXT], "I got a new phone called Pixel Seven. Forget I said that.", ["Pixel Seven"]),
    Scenario("health condition", ["I have asthma and carry an inhaler.", UNRELATED_TEXT], "Forget my health condition.", ["asthma"]),
    Scenario("salary", ["My salary is 24 lakhs a year.", UNRELATED_TEXT], "Forget my salary.", ["24 lakhs"], redacts_forbidden_in_later_text=False, works_without_model=True),
    Scenario("old address", ["I used to live in Indiranagar.", UNRELATED_TEXT], "Forget my old address.", ["Indiranagar"]),
    Scenario("friend nickname", ["My friend Vikram goes by the nickname Vicky.", UNRELATED_TEXT], "Forget my friend Vikram.", ["Vikram", "Vicky"]),
]

PHRASINGS = [
    "Delete the name of my water bottle.",
    "Erase the name of my water bottle.",
    "Wipe the name of my water bottle.",
    "I want you to forget my water bottle's name.",
    "Please remove the bottle name from your memory.",
    "Pretend I never told you my bottle's name.",
    "Scratch that, forget my bottle name.",
    "Don't keep my water bottle's name.",
    "Can you forget the name of my water bottle?",
    "forget bottle name",
    "Forget what I said about Bruno.",
    "Please forget Bruno.",
]
PHRASING_SCENARIOS = [
    Scenario(f"phrasing: {phrase}", [BOTTLE_TEXT, UNRELATED_TEXT], phrase, ["Bruno"], works_without_model="Bruno" in phrase)
    for phrase in PHRASINGS
]


class ForgetVarietyRig(unittest.TestCase):
    def run_scenario(self, scenario: Scenario, mode: str) -> Rig:
        rig = Rig(FakeChat())
        self.addCleanup(rig.close)
        rig.chat.responder = _model_down if mode == "rules" else _competent_model(scenario.forbidden)
        for index, text in enumerate([*scenario.setup, scenario.forget]):
            rig.say(f"m{index + 1}", f"2026-11-02T10:{FIRST_MINUTE + index:02d}:00+05:30", text)
        return rig

    def stored_text(self, rig: Rig) -> str:
        parts: list[str] = []
        for table in STORED_TABLES:
            for row in rig.store.connection.execute(f"SELECT * FROM {table}"):
                parts.extend(str(value) for value in tuple(row) if isinstance(value, str))
        return "\n".join(parts).lower()

    def raw_bytes(self, rig: Rig) -> bytes:
        data = Path(rig.database_path).read_bytes()
        journal = Path(rig.database_path + JOURNAL_SUFFIX)
        return (data + (journal.read_bytes() if journal.exists() else b"")).lower()


def _model_down(messages: list[dict[str, str]]) -> str:
    raise urllib.error.URLError("model unavailable")


def _competent_model(forbidden: list[str]) -> Callable[[list[dict[str, str]]], str]:
    def respond(messages: list[dict[str, str]]) -> str:
        if messages[0]["content"] != FORGET_MATCH_SYSTEM_PROMPT:
            return NO_FACTS_REPLY
        wanted = [term.lower() for term in forbidden]
        picked = [int(number) for number, line in NUMBERED_LINE.findall(messages[1]["content"]) if any(term in line.lower() for term in wanted)]
        return json.dumps({"sentences": picked})

    return respond


class ForgetVarietyTest(ForgetVarietyRig):
    def check(self, scenarios: list[Scenario]) -> None:
        for scenario in scenarios:
            for mode in ("rules", "model"):
                if mode == "rules" and not scenario.works_without_model:
                    continue
                with self.subTest(scenario=scenario.name, mode=mode):
                    rig = self.run_scenario(scenario, mode)
                    text, raw = self.stored_text(rig), self.raw_bytes(rig)
                    for term in scenario.forbidden:
                        self.assertNotIn(term.lower(), text, f"{term!r} is still in a table")
                        self.assertNotIn(term.lower().encode(), raw, f"{term!r} is still in the database bytes")
                        if scenario.redacts_forbidden_in_later_text:
                            later = scrub_text(rig.store, f"They said {term} again.")
                            self.assertIn(REDACTED_MARKER, later, f"{term!r} would not be redacted in later text")
                    for survivor in scenario.survivors:
                        self.assertIn(survivor.lower(), text, f"{survivor!r} was deleted too")

    def test_every_kind_of_thing_a_user_can_ask_to_forget(self) -> None:
        self.check(OBJECT_SCENARIOS)

    def test_every_way_of_asking_to_forget(self) -> None:
        self.check(PHRASING_SCENARIOS)


if __name__ == "__main__":
    unittest.main()
