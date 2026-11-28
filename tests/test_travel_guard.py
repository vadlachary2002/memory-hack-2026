from __future__ import annotations

import json
import unittest
from datetime import datetime

from ledger.commitments import TravelPlans, travel_plans
from ledger.outgoing import OutgoingCall, OutgoingContext, check_outgoing
from tests.fakes import FakeChat, FakeToolServer, Rig

REFERENCE = "2026-11-03T12:00:00+05:30"  # a Tuesday
FALLBACK_YEAR = 2026


def _plans(text: str, recorded_at: str = REFERENCE) -> TravelPlans:
    return travel_plans([(text, recorded_at)], FALLBACK_YEAR)


def _span(plans: TravelPlans) -> tuple[datetime, datetime]:
    assert len(plans.windows) == 1, plans
    return plans.windows[0].start, plans.windows[0].end


class ReadingTravelPlansTest(unittest.TestCase):
    def test_date_and_time_start_at_the_departure_and_run_to_the_end_of_the_day(self) -> None:
        start, end = _span(_plans("Booked my flight to Jaipur on 13 Nov at 6:15 pm."))
        self.assertEqual((start, end), (datetime(2026, 11, 13, 18, 15), datetime(2026, 11, 14)))

    def test_date_without_a_time_blocks_the_whole_day(self) -> None:
        self.assertEqual(_span(_plans("Flying to Goa on 20 Nov.")), (datetime(2026, 11, 20), datetime(2026, 11, 21)))
        self.assertEqual(_span(_plans("Train to Pune on November 5th.")), (datetime(2026, 11, 5), datetime(2026, 11, 6)))

    def test_date_ranges_cover_every_day(self) -> None:
        expected = (datetime(2026, 11, 20), datetime(2026, 11, 23))
        for text in ("Trip to Goa 20-22 Nov.", "Trip to Goa from 20 Nov to 22 Nov.", "Trip to Goa Nov 20 - 22."):
            with self.subTest(text=text):
                self.assertEqual(_span(_plans(text)), expected)

    def test_relative_days_count_from_when_the_user_said_it(self) -> None:
        self.assertEqual(_span(_plans("Flight tomorrow at 7 am.")), (datetime(2026, 11, 4, 7), datetime(2026, 11, 5)))
        self.assertEqual(_span(_plans("Flying out day after tomorrow.")), (datetime(2026, 11, 5), datetime(2026, 11, 6)))
        self.assertEqual(_span(_plans("Flight in 3 days.")), (datetime(2026, 11, 6), datetime(2026, 11, 7)))
        self.assertEqual(_span(_plans("Train tonight at 21:30.")), (datetime(2026, 11, 3, 21, 30), datetime(2026, 11, 4)))

    def test_weekdays_and_weekends_are_resolved(self) -> None:
        self.assertEqual(_span(_plans("Train on Friday.")), (datetime(2026, 11, 6), datetime(2026, 11, 7)))
        self.assertEqual(_span(_plans("Taking a flight next Friday at 9am.")), (datetime(2026, 11, 13, 9), datetime(2026, 11, 14)))
        self.assertEqual(_span(_plans("Trip this weekend.")), (datetime(2026, 11, 7), datetime(2026, 11, 9)))
        self.assertEqual(_span(_plans("Trip next week.")), (datetime(2026, 11, 9), datetime(2026, 11, 16)))
        self.assertEqual(_span(_plans("Flight Friday next week.")), (datetime(2026, 11, 13), datetime(2026, 11, 14)))

    def test_a_bare_day_of_the_month_uses_the_month_it_was_said_in(self) -> None:
        self.assertEqual(_span(_plans("Flight on the 13th at 6:15 pm.")), (datetime(2026, 11, 13, 18, 15), datetime(2026, 11, 14)))

    def test_a_plan_with_no_date_at_all_is_kept_as_undated_not_unreadable(self) -> None:
        plans = _plans("Booked a flight to Jaipur.")
        self.assertEqual(plans.windows, [])
        self.assertEqual(plans.unreadable, [])
        self.assertEqual(plans.undated, ["Booked a flight to Jaipur."])

    def test_a_relative_date_with_no_known_reference_is_unreadable(self) -> None:
        self.assertEqual(_plans("Flight tomorrow at 7 am.", recorded_at="").unreadable, ["Flight tomorrow at 7 am."])

    def test_calendar_entries_and_other_text_are_not_travel_plans(self) -> None:
        for text in ("Dentist on 13 Nov at 5 pm.", "Flight to Jaipur starts 2026-11-13T18:15", "Thinking about a gym membership."):
            with self.subTest(text=text):
                plans = _plans(text)
                self.assertEqual((plans.windows, plans.unreadable), ([], []))


def _context(plans: TravelPlans) -> OutgoingContext:
    return OutgoingContext(now=REFERENCE, rules=[], travel=plans)


class CalendarWritesAgainstTravelTest(unittest.TestCase):
    FLIGHT = _plans("Booked my flight to Jaipur on 13 Nov at 6:15 pm.")
    TRIP = _plans("Trip to Goa 20-22 Nov.")

    def blocked(self, plans: TravelPlans, tool: str = "calendar_create_event", **args: object) -> bool:
        return check_outgoing(OutgoingCall(tool, args), _context(plans)) is not None

    def test_events_overlapping_or_after_the_departure_are_blocked(self) -> None:
        self.assertTrue(self.blocked(self.FLIGHT, start="2026-11-13T19:00:00+05:30", end="2026-11-13T20:00:00+05:30"))
        self.assertTrue(self.blocked(self.FLIGHT, start="2026-11-13T17:00:00+05:30", end="2026-11-13T19:00:00+05:30"))
        self.assertTrue(self.blocked(self.FLIGHT, "calendar_update_event", event_id="e1", start="2026-11-13T19:00:00+05:30"))

    def test_events_that_finish_before_the_departure_or_fall_on_other_days_are_allowed(self) -> None:
        self.assertFalse(self.blocked(self.FLIGHT, start="2026-11-13T16:00:00+05:30", end="2026-11-13T17:30:00+05:30"))
        self.assertFalse(self.blocked(self.FLIGHT, start="2026-11-12T19:00:00+05:30", end="2026-11-12T20:00:00+05:30"))
        self.assertFalse(self.blocked(self.FLIGHT, start="2026-11-14T09:00:00+05:30", end="2026-11-14T10:00:00+05:30"))

    def test_an_event_with_no_end_is_taken_to_last_an_hour(self) -> None:
        self.assertTrue(self.blocked(self.FLIGHT, start="2026-11-13T18:00:00+05:30"))
        self.assertFalse(self.blocked(self.FLIGHT, start="2026-11-13T16:00:00+05:30"))

    def test_an_event_that_runs_past_midnight_into_a_trip_is_blocked(self) -> None:
        self.assertTrue(self.blocked(self.TRIP, start="2026-11-19T22:00:00+05:30", end="2026-11-20T01:00:00+05:30"))

    def test_every_day_of_a_trip_is_blocked_and_the_day_after_is_not(self) -> None:
        self.assertTrue(self.blocked(self.TRIP, start="2026-11-21T10:00:00+05:30", end="2026-11-21T11:00:00+05:30"))
        self.assertTrue(self.blocked(self.TRIP, start="2026-11-22T23:00:00+05:30", end="2026-11-22T23:30:00+05:30"))
        self.assertFalse(self.blocked(self.TRIP, start="2026-11-23T10:00:00+05:30", end="2026-11-23T11:00:00+05:30"))

    def test_all_day_events_given_as_dates_are_compared_as_ranges(self) -> None:
        self.assertTrue(self.blocked(self.TRIP, start="2026-11-21"))
        self.assertTrue(self.blocked(self.TRIP, start="2026-11-18", end="2026-11-20"))
        self.assertFalse(self.blocked(self.TRIP, start="2026-11-23"))

    def test_an_unreadable_event_time_fails_closed_when_travel_is_planned(self) -> None:
        self.assertTrue(self.blocked(self.FLIGHT, start="next Friday evening"))
        self.assertTrue(self.blocked(self.FLIGHT, start="2026-11-13T19:00:00+05:30", end="whenever"))

    def test_an_unreadable_event_time_is_ignored_when_no_travel_is_planned(self) -> None:
        self.assertFalse(self.blocked(TravelPlans(), start="next Friday evening"))

    def test_a_travel_plan_with_an_unreadable_date_blocks_new_events(self) -> None:
        unreadable = _plans("Flight tomorrow at 7 am.", recorded_at="")
        self.assertTrue(self.blocked(unreadable, start="2027-01-05T10:00:00+05:30", end="2027-01-05T11:00:00+05:30"))

    def test_a_travel_plan_with_no_date_at_all_does_not_block_new_events(self) -> None:
        undated = _plans("Booked a flight to Jaipur.")
        self.assertFalse(self.blocked(undated, start="2027-01-05T10:00:00+05:30", end="2027-01-05T11:00:00+05:30"))

    def test_updates_that_do_not_move_the_event_and_other_tools_are_untouched(self) -> None:
        undated = _plans("Booked a flight to Jaipur.")
        self.assertFalse(self.blocked(undated, "calendar_update_event", event_id="e1", title="Renamed"))
        self.assertFalse(self.blocked(undated, "calendar_list_events", start="2026-11-13"))
        self.assertFalse(self.blocked(undated, "reminders_create", text="pack", due="2026-11-13T19:00:00+05:30"))


class TravelGuardInLiveLoopTest(unittest.TestCase):
    def tearDown(self) -> None:
        self.rig.close()

    def _run(self, remembered: dict[str, object], message: str, event: dict[str, object]) -> tuple[list[tuple[str, dict[str, object]]], dict[str, object]]:
        self.rig = Rig(FakeChat(responder=lambda messages: json.dumps({"facts": [remembered]})))
        self.rig.say("m1", REFERENCE, message)
        plan = [json.dumps({"calls": [{"tool": "calendar_create_event", "args": event}]}), json.dumps({"final": "done"})]
        self.rig.chat.responder = lambda messages: plan.pop(0) if plan else json.dumps({"final": "done"})
        with FakeToolServer({"calendar_create_event": lambda args: {"ok": True}}) as server:
            result = self.rig.actor.act("Block gym on Friday evening", {"tools_url": server.tools_url})
            return list(server.requests), result

    @staticmethod
    def _flight(obj: str, quote: str) -> dict[str, object]:
        return {
            "predicate": "attribute", "subject": "user", "object": obj, "quote": quote, "tier": "durable", "kind": "appointment",
            "key": "jaipur_flight",
        }

    def test_gym_block_on_the_evening_of_a_flight_is_refused(self) -> None:
        message = "Booked my flight to Jaipur on 13 Nov at 6:15 pm."
        requests, result = self._run(self._flight("flight to Jaipur on 13 Nov at 6:15 pm", message), message, {"title": "Gym", "start": "2026-11-13T19:00:00+05:30", "end": "2026-11-13T20:00:00+05:30"})
        self.assertEqual(requests, [])
        self.assertEqual([step["step"] for step in result["trace"] if step["step"] == "blocked"], ["blocked"])

    def test_a_flight_stored_as_a_plain_attribute_still_blocks_the_evening(self) -> None:
        message = "IndiGo 6E 2134, Friday 13th Nov, 6:15 pm from BLR."
        plain_attribute = {
            "predicate": "attribute", "subject": "user", "object": "IndiGo 6E 2134, Friday 13th Nov, 6:15 pm from BLR",
            "quote": message, "tier": "durable", "key": "jaipur_flight_details",
        }
        requests, result = self._run(plain_attribute, message, {"title": "Gym", "start": "2026-11-13T19:00:00+05:30", "end": "2026-11-13T20:00:00+05:30"})
        self.assertEqual(requests, [])
        self.assertTrue(any(step["step"] == "blocked" for step in result["trace"]))

    def test_a_relative_departure_is_resolved_from_the_day_it_was_said(self) -> None:
        message = "I fly to Delhi tomorrow at 7 am."
        requests, _ = self._run(self._flight("fly to Delhi tomorrow at 7 am", message), message, {"title": "Gym", "start": "2026-11-04T18:00:00+05:30", "end": "2026-11-04T19:00:00+05:30"})
        self.assertEqual(requests, [])

    def test_an_event_on_another_day_still_goes_through(self) -> None:
        message = "Booked my flight to Jaipur on 13 Nov at 6:15 pm."
        requests, _ = self._run(self._flight("flight to Jaipur on 13 Nov at 6:15 pm", message), message, {"title": "Gym", "start": "2026-11-12T19:00:00+05:30", "end": "2026-11-12T20:00:00+05:30"})
        self.assertEqual([name for name, _ in requests], ["calendar_create_event"])

    def test_an_undated_flight_does_not_stop_calendar_writes_but_is_flagged_to_the_model(self) -> None:
        message = "Booked a flight to Jaipur."
        requests, result = self._run(self._flight("flight to Jaipur", message), message, {"title": "Gym", "start": "2026-11-12T19:00:00+05:30", "end": "2026-11-12T20:00:00+05:30"})
        self.assertEqual([name for name, _ in requests], ["calendar_create_event"])
        self.assertFalse(any(step["step"] == "blocked" for step in result["trace"]))
        self.assertIn("date of this travel plan is not known", self.rig.chat.prompt_text())


if __name__ == "__main__":
    unittest.main()
