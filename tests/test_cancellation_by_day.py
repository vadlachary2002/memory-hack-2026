from __future__ import annotations

import unittest

from ledger.constants import AttrKind, Domain, Predicate, Tier
from ledger.extractor import CandidateFact
from tests.fakes import FakeChat, Rig

DINNER = "Also I'm hosting Kavya and Rohan for dinner this Saturday, the 7th."


def _write(rig: Rig, message_id: str, text: str, kind: AttrKind, key: str) -> None:
    session_id = rig.store.begin_session(message_id, "2026-11-02T10:00:00+05:30")
    turn_id = rig.store.add_turn(session_id, 0, "user", text)
    candidate = CandidateFact(
        predicate=Predicate.ATTRIBUTE, object_text=text.rstrip("."), quote=text, domains=[Domain.GENERAL],
        tier=Tier.PASSING, attr_kind=kind, attr_key=key,
    )
    rig.ingestor.fact_writer.write([candidate], turn_id, session_id)


class CancellationByDayTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rig = Rig(FakeChat())
        self.addCleanup(self.rig.close)
        _write(self.rig, "m1", DINNER, AttrKind.APPOINTMENT, "hosting_dinner")

    def live_quotes(self) -> list[str]:
        return [fact["quote"] for fact in self.rig.store.live_facts()]

    def test_cancelling_the_same_day_and_plan_closes_it(self) -> None:
        _write(self.rig, "m2", "Saturday dinner is cancelled.", AttrKind.CANCELLATION, "saturday_dinner")
        self.assertNotIn(DINNER, self.live_quotes())

    def test_cancelling_something_else_that_day_keeps_it(self) -> None:
        _write(self.rig, "m2", "Saturday gym is cancelled.", AttrKind.CANCELLATION, "saturday_gym")
        self.assertIn(DINNER, self.live_quotes())


if __name__ == "__main__":
    unittest.main()
