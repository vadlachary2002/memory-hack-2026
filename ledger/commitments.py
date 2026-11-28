from __future__ import annotations

import re
from datetime import datetime

MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
MONTH_PATTERN = "|".join(MONTHS)
TRAVEL_WORDS = re.compile(r"(?i)\b(?:flight|flying|fly|train|bus|trip|travel(?:l?ing)?)\b")
DAY_THEN_MONTH = re.compile(rf"(?i)\b(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<month>{MONTH_PATTERN})[a-z]*")
MONTH_THEN_DAY = re.compile(rf"(?i)\b(?P<month>{MONTH_PATTERN})[a-z]*\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\b")
CLOCK_TIME = re.compile(r"(?i)\b(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<meridiem>am|pm)\b")
ISO_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")


def travel_departures(commitment_texts: list[str], year: int) -> list[datetime]:
    departures: list[datetime] = []
    for text in commitment_texts:
        if not TRAVEL_WORDS.search(text) or ISO_TIMESTAMP.search(text):
            continue
        departure = _departure_in(text, year)
        if departure is not None:
            departures.append(departure)
    return departures


def clashing_departure(start: object, end: object, departures: list[datetime]) -> datetime | None:
    try:
        event_start = datetime.fromisoformat(str(start)).replace(tzinfo=None)
        event_end = datetime.fromisoformat(str(end)).replace(tzinfo=None) if end else event_start
    except ValueError:
        return None
    for departure in departures:
        if event_start.date() == departure.date() and event_end > departure:
            return departure
    return None


def _departure_in(text: str, year: int) -> datetime | None:
    date_match = DAY_THEN_MONTH.search(text) or MONTH_THEN_DAY.search(text)
    time_match = CLOCK_TIME.search(text)
    if date_match is None or time_match is None:
        return None
    hour = int(time_match.group("hour")) % 12 + (12 if time_match.group("meridiem").lower() == "pm" else 0)
    month = MONTHS.index(date_match.group("month").lower()[:3]) + 1
    try:
        return datetime(year, month, int(date_match.group("day")), hour, int(time_match.group("minute") or 0))
    except ValueError:
        return None
