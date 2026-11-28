from __future__ import annotations

import unittest

from ledger.constants import USER_ENTITY_ID, AttrKind, Domain, Predicate, Tier
from ledger.extractor import CandidateFact
from tests.fakes import FakeChat, Rig

DAY_ONE = "2026-11-02T10:00:00+05:30"
DAY_TWO = "2026-11-03T10:00:00+05:30"


def _candidate(
    predicate: Predicate, object_text: str, quote: str | None = None, kind: AttrKind | None = None, key: str | None = None, **extra: object
) -> CandidateFact:
    return CandidateFact(
        predicate=predicate, object_text=object_text, quote=quote or object_text, domains=[Domain.GENERAL], tier=Tier.DURABLE,
        attr_kind=kind, attr_key=key, **extra,
    )


class SupersessionRig(unittest.TestCase):
    def setUp(self) -> None:
        self.rig = Rig(FakeChat())
        self.message_count = 0

    def tearDown(self) -> None:
        self.rig.close()

    def write(self, *candidates: CandidateFact, at: str = DAY_ONE) -> list[int]:
        self.message_count += 1
        session_id = self.rig.store.begin_session(f"m{self.message_count}", at)
        turn_id = self.rig.store.add_turn(session_id, 0, "user", "source text")
        return self.rig.ingestor.fact_writer.write(list(candidates), turn_id, session_id)

    def live(self, predicate: str) -> list[str]:
        return [fact["object_text"] for fact in self.rig.store.live_facts() if fact["predicate"] == predicate]

    def closed(self, predicate: str, attr_key: str | None = None) -> list[str]:
        return [fact["object_text"] for fact in self.rig.store.superseded_versions(USER_ENTITY_ID, predicate, attr_key)]


class SingleValuedTest(SupersessionRig):
    def test_a_new_home_replaces_the_old_one_and_the_old_one_is_kept_as_history(self) -> None:
        self.write(_candidate(Predicate.LIVES_IN, "Pune"))
        self.write(_candidate(Predicate.LIVES_IN, "Mumbai"), at=DAY_TWO)
        self.assertEqual(self.live("lives_in"), ["Mumbai"])
        self.assertEqual(self.closed("lives_in"), ["Pune"])

    def test_the_same_value_again_is_a_no_op_even_with_different_case(self) -> None:
        self.assertEqual(len(self.write(_candidate(Predicate.LIVES_IN, "Pune"))), 1)
        self.assertEqual(self.write(_candidate(Predicate.LIVES_IN, "pune"), at=DAY_TWO), [])
        self.assertEqual(self.live("lives_in"), ["Pune"])
        self.assertEqual(self.closed("lives_in"), [])

    def test_a_new_employer_replaces_the_old_one(self) -> None:
        self.write(_candidate(Predicate.WORKS_AT, "Ledgerly"))
        self.write(_candidate(Predicate.WORKS_AT, "Zentrax"), at=DAY_TWO)
        self.assertEqual(self.live("works_at"), ["Zentrax"])

    def test_a_new_manager_replaces_the_old_manager(self) -> None:
        self.write(_candidate(Predicate.REPORTS_TO, "Nikhil", object_entity_name="Nikhil", role="manager"))
        self.write(_candidate(Predicate.REPORTS_TO, "Raj", object_entity_name="Raj", role="manager"), at=DAY_TWO)
        self.assertEqual(self.live("reports_to"), ["Raj"])
        self.assertEqual(self.closed("reports_to"), ["Nikhil"])

    def test_preferences_accumulate_instead_of_replacing_each_other(self) -> None:
        self.write(_candidate(Predicate.PREFERENCE, "jazz", "I like jazz."))
        self.write(_candidate(Predicate.PREFERENCE, "tea", "I like tea."), at=DAY_TWO)
        self.assertCountEqual(self.live("preference"), ["jazz", "tea"])


class AppointmentTest(SupersessionRig):
    def appointment(self, object_text: str, key: str) -> CandidateFact:
        return _candidate(Predicate.ATTRIBUTE, object_text, kind=AttrKind.APPOINTMENT, key=key)

    def test_a_reschedule_with_the_same_key_replaces_the_old_time(self) -> None:
        self.write(self.appointment("Dentist Thursday 5 Nov 5 pm", "dentist"))
        self.write(self.appointment("Dentist Friday 6 Nov 6 pm", "dentist"), at=DAY_TWO)
        self.assertEqual(self.live("attribute"), ["Dentist Friday 6 Nov 6 pm"])
        self.assertEqual(self.closed("attribute", "appointment:dentist"), ["Dentist Thursday 5 Nov 5 pm"])

    def test_a_reschedule_with_a_different_key_is_matched_by_topic_words(self) -> None:
        self.write(self.appointment("Dentist Thursday 5 Nov 5 pm", "dentist"))
        self.write(self.appointment("Dentist moved to Friday 6 Nov 6 pm", "dentist_visit"), at=DAY_TWO)
        self.assertEqual(self.live("attribute"), ["Dentist moved to Friday 6 Nov 6 pm"])

    def test_two_appointments_that_only_share_a_place_name_do_not_replace_each_other(self) -> None:
        self.write(self.appointment("My cousin Priya's engagement is on Saturday, 14th November in Jaipur.", "priya_engagement"))
        self.write(self.appointment("Booked my flight for Jaipur.", "jaipur_flight"), at=DAY_TWO)
        self.assertCountEqual(
            self.live("attribute"),
            ["My cousin Priya's engagement is on Saturday, 14th November in Jaipur.", "Booked my flight for Jaipur."],
        )

    def test_a_reschedule_still_replaces_when_the_shared_word_is_a_common_noun(self) -> None:
        self.write(self.appointment("Dentist appointment with Dr. Shah on Thursday 5 Nov at 5 pm", "dentist"))
        self.write(self.appointment("Moved my dentist appointment to Friday 6 Nov at 6 pm", "dentist_visit"), at=DAY_TWO)
        self.assertEqual(self.live("attribute"), ["Moved my dentist appointment to Friday 6 Nov at 6 pm"])

    def test_unrelated_appointments_stay_live_side_by_side(self) -> None:
        self.write(self.appointment("Dentist Friday 6 Nov 6 pm", "dentist"))
        self.write(self.appointment("Badminton Tuesday 7:30 pm", "badminton"), at=DAY_TWO)
        self.assertCountEqual(self.live("attribute"), ["Dentist Friday 6 Nov 6 pm", "Badminton Tuesday 7:30 pm"])

    def test_a_cancellation_closes_the_matching_appointment_and_is_itself_kept(self) -> None:
        self.write(self.appointment("Dinner with Kavya and Rohan on Saturday", "dinner"))
        self.write(_candidate(Predicate.ATTRIBUTE, "Saturday dinner with Kavya and Rohan is cancelled", kind=AttrKind.CANCELLATION, key="dinner_cancelled"), at=DAY_TWO)
        self.assertEqual(self.live("attribute"), ["Saturday dinner with Kavya and Rohan is cancelled"])
        self.assertEqual(self.closed("attribute", "appointment:dinner"), ["Dinner with Kavya and Rohan on Saturday"])

    def test_a_cancellation_of_something_else_leaves_the_appointment_alone(self) -> None:
        self.write(self.appointment("Dentist Friday 6 Nov 6 pm", "dentist"))
        self.write(_candidate(Predicate.ATTRIBUTE, "Gym session today is cancelled", kind=AttrKind.CANCELLATION, key="gym_today"), at=DAY_TWO)
        self.assertIn("Dentist Friday 6 Nov 6 pm", self.live("attribute"))


class RoutineTest(SupersessionRig):
    def test_a_new_routine_time_replaces_the_old_one(self) -> None:
        self.write(_candidate(Predicate.ATTRIBUTE, "Gym every morning at 6:30 am", kind=AttrKind.ROUTINE, key="gym_time"))
        self.write(_candidate(Predicate.ATTRIBUTE, "Gym evenings at 7 pm", kind=AttrKind.ROUTINE, key="gym_time"), at=DAY_TWO)
        self.assertEqual(self.live("attribute"), ["Gym evenings at 7 pm"])
        self.assertEqual(self.closed("attribute", "routine:gym_time"), ["Gym every morning at 6:30 am"])


class RelationshipEndingTest(SupersessionRig):
    def test_an_ended_relationship_closes_the_fact_and_writes_nothing_new(self) -> None:
        self.write(_candidate(Predicate.PARTNER_OF, "Kavya", object_entity_name="Kavya", role="girlfriend"))
        self.assertEqual(self.live("partner_of"), ["Kavya"])
        written = self.write(_candidate(Predicate.PARTNER_OF, "Kavya", object_entity_name="Kavya", role="girlfriend", ends_fact=True), at=DAY_TWO)
        self.assertEqual(written, [])
        self.assertEqual(self.live("partner_of"), [])
        self.assertEqual(self.closed("partner_of"), ["Kavya"])

    def test_ending_one_relationship_does_not_touch_another_person(self) -> None:
        self.write(_candidate(Predicate.FRIEND_OF, "Rohan", object_entity_name="Rohan", role="friend"))
        self.write(_candidate(Predicate.FRIEND_OF, "Priya", object_entity_name="Priya", role="friend"))
        self.write(_candidate(Predicate.FRIEND_OF, "Rohan", object_entity_name="Rohan", role="friend", ends_fact=True), at=DAY_TWO)
        self.assertEqual(self.live("friend_of"), ["Priya"])


if __name__ == "__main__":
    unittest.main()
