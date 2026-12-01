from __future__ import annotations

import unittest

from ledger.constants import AttrKind, Domain, EntityType, Predicate, Tier
from ledger.extractor import CandidateFact
from ledger.query import parse_question
from ledger.recall import Recaller
from ledger.state import rebuild_state
from tests.fakes import FakeChat, Rig

DINNER = "Also I'm hosting Kavya and Rohan for dinner this Saturday, the 7th."
TODO = "Yeah I need to book tickets and also buy a gift for Priya."


def _write(rig: Rig, message_id: str, when: str, text: str, kind: AttrKind, key: str) -> None:
    session_id = rig.store.begin_session(message_id, when)
    turn_id = rig.store.add_turn(session_id, 0, "user", text)
    candidate = CandidateFact(
        predicate=Predicate.ATTRIBUTE, object_text=text.rstrip("."), quote=text, domains=[Domain.GENERAL],
        tier=Tier.PASSING, attr_kind=kind, attr_key=key,
    )
    rig.ingestor.fact_writer.write([candidate], turn_id, session_id)
    rebuild_state(rig.store)


class StateTablesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rig = Rig(FakeChat())
        self.addCleanup(self.rig.close)
        self.rig.store.upsert_entity("Kavya", EntityType.PERSON)
        self.rig.store.upsert_entity("Rohan", EntityType.PERSON)
        _write(self.rig, "m1", "2026-11-02T19:00:00+05:30", DINNER, AttrKind.APPOINTMENT, "hosting_dinner")
        _write(self.rig, "m2", "2026-11-02T20:00:00+05:30", TODO, AttrKind.TODO, "jaipur_prep")

    def plan(self) -> dict[str, object]:
        return dict(self.rig.store.plans()[0])

    def test_a_plan_gets_its_day_people_and_status(self) -> None:
        plan = self.plan()
        self.assertEqual((plan["starts_at"], plan["status"]), ("2026-11-07T00:00", "planned"))
        self.assertIn("Kavya", plan["people_json"])

    def test_a_cancellation_marks_the_plan_cancelled_and_recall_says_so(self) -> None:
        _write(self.rig, "m3", "2026-11-03T21:00:00+05:30", "Saturday dinner is cancelled.", AttrKind.CANCELLATION, "saturday_dinner")
        self.assertEqual(self.plan()["status"], "cancelled")
        lines = Recaller(self.rig.store).recall(parse_question("Anything important this week?", self.rig.store), 3000).lines
        self.assertTrue(any("CANCELLED" in line for line in lines) or not any("hosting Kavya" in line for line in lines))

    def test_a_plan_whose_day_has_passed_is_marked_past(self) -> None:
        _write(self.rig, "m3", "2026-11-09T09:00:00+05:30", "Morning, back at work after the weekend trip planning.", AttrKind.TODO, "noise")
        self.assertEqual(self.plan()["status"], "past")

    def test_a_compound_todo_splits_and_a_booking_closes_only_its_part(self) -> None:
        _write(self.rig, "m3", "2026-11-03T10:00:00+05:30", "Booked my flight for Jaipur.", AttrKind.APPOINTMENT, "jaipur_flight")
        todos = {todo["text"]: todo["status"] for todo in self.rig.store.todos()}
        self.assertEqual(todos, {"Yeah I need to book tickets": "done", "buy a gift for Priya": "open"})
        todo_fact = next(fact for fact in self.rig.store.live_facts() if fact["quote"] == TODO)
        line = Recaller(self.rig.store).line_for(todo_fact)
        self.assertIn("STILL OPEN: buy a gift for Priya", line)

    def test_forgetting_a_fact_drops_its_state_rows(self) -> None:
        plan_fact_id = int(self.plan()["fact_id"])
        self.rig.store.tombstone_fact(plan_fact_id)
        rebuild_state(self.rig.store)
        self.assertEqual(self.rig.store.plans(), [])

    def test_a_question_about_a_day_finds_the_plan_on_that_day(self) -> None:
        recalled = Recaller(self.rig.store).recall(parse_question("What do I have on Saturday?", self.rig.store), 3000)
        self.assertTrue(recalled.has_signal)
        self.assertTrue(any("hosting Kavya" in line for line in recalled.lines))

    def test_a_question_about_another_day_does_not_pull_it_in(self) -> None:
        recalled = Recaller(self.rig.store).recall(parse_question("What do I have on Wednesday?", self.rig.store), 3000)
        self.assertFalse(any("hosting Kavya" in line for line in recalled.lines))


if __name__ == "__main__":
    unittest.main()
