from __future__ import annotations

import unittest
from datetime import datetime

from ledger.commitments import clashing_departure, travel_departures

MONDAY_2_NOV = "2026-11-02T08:40:00+05:30"
THURSDAY_12_NOV = "2026-11-12T10:00:00+05:30"
YEAR = 2026


def _windows(text: str, recorded: str | None = MONDAY_2_NOV) -> list:
    item = text if recorded is None else (text, recorded)
    return travel_departures([item], YEAR, now=recorded)


def _clash(windows: list, start: str, end: str | None = None) -> bool:
    return clashing_departure(start, end, windows) is not None


class AbsoluteDatesTest(unittest.TestCase):
    FLIGHT = "IndiGo 6E 2134, Friday 13th Nov, 6:15 pm from BLR."

    def test_flight_with_only_a_code_date_and_time_is_recognised_as_travel(self) -> None:
        self.assertEqual(len(_windows(self.FLIGHT)), 1)

    def test_events_after_the_departure_clash_and_earlier_ones_do_not(self) -> None:
        windows = _windows(self.FLIGHT)
        self.assertTrue(_clash(windows, "2026-11-13T19:00:00+05:30", "2026-11-13T20:00:00+05:30"))
        self.assertFalse(_clash(windows, "2026-11-13T10:00:00+05:30", "2026-11-13T10:30:00+05:30"))
        self.assertFalse(_clash(windows, "2026-11-13T17:15:00+05:30", "2026-11-13T18:15:00+05:30"))
        self.assertFalse(_clash(windows, "2026-11-12T19:00:00+05:30", "2026-11-12T20:00:00+05:30"))

    def test_date_only_travel_blocks_the_whole_day(self) -> None:
        windows = _windows("I'm travelling on 13th Nov.")
        self.assertTrue(_clash(windows, "2026-11-13T09:00:00+05:30", "2026-11-13T09:30:00+05:30"))
        self.assertFalse(_clash(windows, "2026-11-14T09:00:00+05:30", "2026-11-14T09:30:00+05:30"))

    def test_month_first_dates_work(self) -> None:
        self.assertTrue(_clash(_windows("Train to Pune on Nov 20."), "2026-11-20T11:00:00+05:30", "2026-11-20T12:00:00+05:30"))


class RangeTest(unittest.TestCase):
    def test_day_range_blocks_every_day_in_it(self) -> None:
        windows = _windows("Trip to Goa 13th to 16th Nov.")
        for day in ("13", "14", "15", "16"):
            self.assertTrue(_clash(windows, f"2026-11-{day}T11:00:00+05:30", f"2026-11-{day}T12:00:00+05:30"), day)
        self.assertFalse(_clash(windows, "2026-11-17T11:00:00+05:30", "2026-11-17T12:00:00+05:30"))
        self.assertFalse(_clash(windows, "2026-11-12T11:00:00+05:30", "2026-11-12T12:00:00+05:30"))

    def test_dash_ranges_and_month_first_ranges_work(self) -> None:
        self.assertTrue(_clash(_windows("Flying out 13-16 Nov."), "2026-11-15T11:00:00+05:30", "2026-11-15T12:00:00+05:30"))
        self.assertTrue(_clash(_windows("Trip Nov 13-16."), "2026-11-16T11:00:00+05:30", "2026-11-16T12:00:00+05:30"))

    def test_two_full_dates_joined_by_to_make_a_range(self) -> None:
        windows = _windows("Travelling 13th Nov to 16th Nov.")
        self.assertTrue(_clash(windows, "2026-11-15T11:00:00+05:30", "2026-11-15T12:00:00+05:30"))


class RelativeDatesTest(unittest.TestCase):
    def test_tomorrow_is_resolved_from_when_the_fact_was_recorded(self) -> None:
        windows = _windows("Flight tomorrow at 9 am.", THURSDAY_12_NOV)
        self.assertTrue(_clash(windows, "2026-11-13T10:00:00+05:30", "2026-11-13T11:00:00+05:30"))
        self.assertFalse(_clash(windows, "2026-11-12T10:00:00+05:30", "2026-11-12T11:00:00+05:30"))

    def test_a_relative_date_is_not_shifted_by_a_later_now(self) -> None:
        windows = travel_departures([("Flight tomorrow at 9 am.", THURSDAY_12_NOV)], YEAR, now="2026-11-20T10:00:00+05:30")
        self.assertTrue(_clash(windows, "2026-11-13T10:00:00+05:30", "2026-11-13T11:00:00+05:30"))

    def test_plain_weekday_is_the_next_one_on_or_after_the_day_it_was_said(self) -> None:
        windows = _windows("Travelling on Friday.")
        self.assertTrue(_clash(windows, "2026-11-06T11:00:00+05:30", "2026-11-06T12:00:00+05:30"))

    def test_next_weekday_is_the_one_in_the_following_week(self) -> None:
        windows = _windows("Travelling next Friday.")
        self.assertTrue(_clash(windows, "2026-11-13T11:00:00+05:30", "2026-11-13T12:00:00+05:30"))
        self.assertFalse(_clash(windows, "2026-11-06T11:00:00+05:30", "2026-11-06T12:00:00+05:30"))

    def test_this_weekend_and_next_week_are_ranges(self) -> None:
        weekend = _windows("Trip this weekend.")
        self.assertTrue(_clash(weekend, "2026-11-08T11:00:00+05:30", "2026-11-08T12:00:00+05:30"))
        self.assertFalse(_clash(weekend, "2026-11-09T11:00:00+05:30", "2026-11-09T12:00:00+05:30"))
        next_week = _windows("Travelling next week.")
        self.assertTrue(_clash(next_week, "2026-11-11T11:00:00+05:30", "2026-11-11T12:00:00+05:30"))
        self.assertFalse(_clash(next_week, "2026-11-16T11:00:00+05:30", "2026-11-16T12:00:00+05:30"))

    def test_an_absolute_date_beats_a_weekday_word(self) -> None:
        windows = _windows("Flight Friday 13th Nov at 6 pm.")
        self.assertTrue(_clash(windows, "2026-11-13T19:00:00+05:30", "2026-11-13T20:00:00+05:30"))
        self.assertFalse(_clash(windows, "2026-11-06T19:00:00+05:30", "2026-11-06T20:00:00+05:30"))


class SafetyTest(unittest.TestCase):
    def test_non_travel_commitments_make_no_windows(self) -> None:
        self.assertEqual(_windows("Dentist on 13th Nov at 6 pm."), [])

    def test_travel_without_any_date_makes_no_window_and_blocks_nothing(self) -> None:
        windows = _windows("Booked my flight for Jaipur.")
        self.assertEqual(windows, [])
        self.assertFalse(_clash(windows, "2026-11-13T19:00:00+05:30", "2026-11-13T20:00:00+05:30"))

    def test_calendar_derived_texts_with_iso_timestamps_are_skipped(self) -> None:
        self.assertEqual(_windows("Flight to Jaipur 2026-11-13T18:15"), [])

    def test_unparseable_event_dates_fail_closed_when_travel_is_known(self) -> None:
        windows = _windows("IndiGo 6E 2134, Friday 13th Nov, 6:15 pm from BLR.")
        self.assertTrue(_clash(windows, "next friday evening"))

    def test_unparseable_event_dates_do_nothing_without_travel(self) -> None:
        self.assertFalse(_clash([], "next friday evening"))

    def test_plain_strings_are_still_accepted_without_a_recorded_date(self) -> None:
        windows = travel_departures(["Flight 13th Nov at 6:15 pm."], YEAR)
        self.assertTrue(_clash(windows, "2026-11-13T19:00:00+05:30", "2026-11-13T20:00:00+05:30"))

    def test_legacy_datetime_departures_still_work(self) -> None:
        legacy = [datetime(2026, 11, 13, 18, 15)]
        self.assertTrue(_clash(legacy, "2026-11-13T19:00:00+05:30", "2026-11-13T20:00:00+05:30"))
        self.assertFalse(_clash(legacy, "2026-11-13T10:00:00+05:30", "2026-11-13T10:30:00+05:30"))

    def test_travel_cue_words_beyond_flight_are_recognised(self) -> None:
        for text in ("Departs 13th Nov at 6 pm.", "Boarding 13th Nov 6 pm.", "Airport run on 13th Nov."):
            with self.subTest(text=text):
                self.assertEqual(len(_windows(text)), 1)


if __name__ == "__main__":
    unittest.main()
