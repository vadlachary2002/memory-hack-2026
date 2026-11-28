from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from ledger.prompts import FORGET_MATCH_SYSTEM_PROMPT
from tests.fakes import FakeChat, Rig

NUMBERED_LINE = re.compile(r"^(\d+)\.\s*(.*)$", re.MULTILINE)
ENDED_RELATIONSHIP = {
    "facts": [{
        "predicate": "partner_of", "subject": "user", "object": "Meera", "quote": "My ex Meera and I broke up last year.",
        "tier": "durable", "role": "ex", "ends": True,
    }]
}


class OrphanEntityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rig = Rig(FakeChat(responder=self._respond))

    def tearDown(self) -> None:
        self.rig.close()

    def _respond(self, messages: list[dict[str, str]]) -> str:
        if messages[0]["content"] == FORGET_MATCH_SYSTEM_PROMPT:
            picked = [int(number) for number, line in NUMBERED_LINE.findall(messages[1]["content"]) if "Meera" in line]
            return json.dumps({"sentences": picked})
        if "Meera" in messages[-1]["content"]:
            return json.dumps(ENDED_RELATIONSHIP)
        return json.dumps({"facts": []})

    def say_all(self, *texts: str) -> None:
        for index, text in enumerate(texts):
            self.rig.say(f"m{index}", f"2026-11-03T10:0{index}:00+05:30", text)

    def entity_names(self) -> list[str]:
        return [row["canonical_name"] for row in self.rig.store.connection.execute("SELECT canonical_name FROM entities")]

    def test_an_ended_relationship_creates_a_person_row_with_no_fact(self) -> None:
        self.say_all("My ex Meera and I broke up last year.")
        self.assertIn("Meera", self.entity_names())
        self.assertEqual(self.rig.store.live_facts(), [])

    def test_forgetting_the_ex_erases_the_person_row_that_no_fact_points_at(self) -> None:
        self.say_all("My ex Meera and I broke up last year.", "I also like filter coffee.", "Forget my ex.")
        self.assertNotIn("Meera", self.entity_names())
        rows = self.rig.store.connection.execute("SELECT * FROM entities").fetchall()
        text = "\n".join(str(value) for row in rows for value in tuple(row) if isinstance(value, str))
        self.assertNotIn("meera", text.lower())
        self.assertNotIn(b"meera", Path(self.rig.database_path).read_bytes().lower())

    def test_a_person_who_is_still_in_other_facts_is_not_erased(self) -> None:
        self.say_all("My ex Meera and I broke up last year.", "Forget my ex.")
        self.assertIn("user", self.entity_names())


if __name__ == "__main__":
    unittest.main()
