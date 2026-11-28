from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
WEEKDAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
MONTH_PATTERN = "|".join(MONTHS)
WEEKDAY_PATTERN = "|".join(WEEKDAYS)
RANGE_CONNECTOR = r"(?:-|–|to|till|until|through)"
DAY_NUMBER = r"\d{1,2}(?:st|nd|rd|th)?"
TRAVEL_WORDS = re.compile(
    r"(?i)\b(?:flight|flying|fly|train|bus|trip|travel(?:l?ing)?|depart(?:s|ure|ing)?|boarding|airport|itinerary)\b"
)
FLIGHT_CODE = re.compile(r"\b(?=[A-Z0-9]*[A-Z])[A-Z0-9]{2}\s?\d{3,4}\b")
DAY_THEN_MONTH = re.compile(rf"(?i)\b(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<month>{MONTH_PATTERN})[a-z]*")
MONTH_THEN_DAY = re.compile(rf"(?i)\b(?P<month>{MONTH_PATTERN})[a-z]*\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\b")
DAY_RANGE_THEN_MONTH = re.compile(
    rf"(?i)\b(?P<first>\d{{1,2}})(?:st|nd|rd|th)?\s*{RANGE_CONNECTOR}\s*(?P<last>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<month>{MONTH_PATTERN})[a-z]*"
)
MONTH_THEN_DAY_RANGE = re.compile(
    rf"(?i)\b(?P<month>{MONTH_PATTERN})[a-z]*\s+(?P<first>\d{{1,2}})(?:st|nd|rd|th)?\s*{RANGE_CONNECTOR}\s*(?P<last>\d{{1,2}})(?:st|nd|rd|th)?\b"
)
BETWEEN_DATES = re.compile(rf"(?i)^\W*{RANGE_CONNECTOR}\W*$")
CLOCK_TIME = re.compile(r"(?i)\b(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<meridiem>am|pm)\b")
ISO_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")
WEEKDAY_REFERENCE = re.compile(rf"(?i)\b(?:(?P<modifier>this|next|coming)\s+)?(?P<day>{WEEKDAY_PATTERN})\b")
DAY_AFTER_TOMORROW = re.compile(r"(?i)\bday\s+after\s+tomorrow\b")
TOMORROW = re.compile(r"(?i)\btomorrow\b")
TODAY = re.compile(r"(?i)\b(?:today|tonight)\b")
THIS_WEEKEND = re.compile(r"(?i)\bthis\s+weekend\b")
NEXT_WEEK = re.compile(r"(?i)\bnext\s+week\b")
NEXT_MODIFIER = "next"
DAYS_PER_WEEK = 7
SATURDAY_INDEX = 5
END_OF_DAY = time(23, 59, 59)
START_OF_DAY = time(0, 0)
ZERO_LENGTH_EVENT = timedelta(minutes=1)
TravelSource = str | tuple[str, str | None]


@dataclass(frozen=True)
class TravelWindow:
    start: datetime
    end: datetime
    label: str


def travel_departures(commitment_texts: list[TravelSource], year: int, now: str | None = None) -> list[TravelWindow]:
    windows: list[TravelWindow] = []
    for item in commitment_texts:
        text, recorded_at = (item, None) if isinstance(item, str) else item
        if not _is_travel(text) or ISO_TIMESTAMP.search(text):
            continue
        window = _window_in(text, _anchor(recorded_at, now, year))
        if window is not None:
            windows.append(window)
    return windows


def clashing_departure(start: object, end: object, departures: list[object]) -> datetime | None:
    try:
        event_start = datetime.fromisoformat(str(start)).replace(tzinfo=None)
        event_end = datetime.fromisoformat(str(end)).replace(tzinfo=None) if end else event_start + ZERO_LENGTH_EVENT
    except ValueError:
        return _start_of(departures[0]) if departures else None
    for departure in departures:
        window = _as_window(departure)
        if event_start < window.end and event_end > window.start:
            return window.start
    return None


def _is_travel(text: str) -> bool:
    return bool(TRAVEL_WORDS.search(text) or FLIGHT_CODE.search(text))


def _anchor(recorded_at: str | None, now: str | None, year: int) -> datetime:
    for candidate in (recorded_at, now):
        try:
            if candidate:
                return datetime.fromisoformat(candidate).replace(tzinfo=None)
        except ValueError:
            continue
    return datetime(year, 1, 1)


def _window_in(text: str, anchor: datetime) -> TravelWindow | None:
    days = _days_in(text, anchor)
    if days is None:
        return None
    first_day, last_day = days
    clock = _clock_in(text)
    start = datetime.combine(first_day, clock or START_OF_DAY)
    return TravelWindow(start, datetime.combine(last_day, END_OF_DAY), text.strip())


def _days_in(text: str, anchor: datetime) -> tuple[date, date] | None:
    return _absolute_days(text, anchor.year) or _relative_days(text, anchor.date())


def _absolute_days(text: str, year: int) -> tuple[date, date] | None:
    for pattern in (DAY_RANGE_THEN_MONTH, MONTH_THEN_DAY_RANGE):
        match = pattern.search(text)
        if match:
            return _pair(year, match.group("month"), match.group("first"), match.group("month"), match.group("last"))
    dated = [(match.start(), match.end(), match.group("month"), match.group("day")) for match in DAY_THEN_MONTH.finditer(text)]
    dated = dated or [(match.start(), match.end(), match.group("month"), match.group("day")) for match in MONTH_THEN_DAY.finditer(text)]
    if len(dated) >= 2 and BETWEEN_DATES.match(text[dated[0][1] : dated[1][0]]):
        return _pair(year, dated[0][2], dated[0][3], dated[1][2], dated[1][3])
    return _pair(year, dated[0][2], dated[0][3], dated[0][2], dated[0][3]) if dated else None


def _pair(year: int, first_month: str, first_day: str, last_month: str, last_day: str) -> tuple[date, date] | None:
    try:
        first = date(year, MONTHS.index(first_month.lower()[:3]) + 1, int(first_day))
        last = date(year, MONTHS.index(last_month.lower()[:3]) + 1, int(last_day))
    except ValueError:
        return None
    return (first, last) if first <= last else None


def _relative_days(text: str, today: date) -> tuple[date, date] | None:
    if DAY_AFTER_TOMORROW.search(text):
        return _single(today + timedelta(days=2))
    if TOMORROW.search(text):
        return _single(today + timedelta(days=1))
    if TODAY.search(text):
        return _single(today)
    if THIS_WEEKEND.search(text):
        saturday = today + timedelta(days=(SATURDAY_INDEX - today.weekday()) % DAYS_PER_WEEK)
        return saturday, saturday + timedelta(days=1)
    if NEXT_WEEK.search(text):
        monday = _next_monday(today)
        return monday, monday + timedelta(days=DAYS_PER_WEEK - 1)
    weekday = WEEKDAY_REFERENCE.search(text)
    return _single(_weekday_date(weekday, today)) if weekday else None


def _weekday_date(match: re.Match[str], today: date) -> date:
    target = WEEKDAYS.index(match.group("day").lower())
    if (match.group("modifier") or "").lower() == NEXT_MODIFIER:
        return _next_monday(today) + timedelta(days=target)
    return today + timedelta(days=(target - today.weekday()) % DAYS_PER_WEEK)


def _next_monday(today: date) -> date:
    return today + timedelta(days=DAYS_PER_WEEK - today.weekday())


def _single(day: date) -> tuple[date, date]:
    return day, day


def _clock_in(text: str) -> time | None:
    match = CLOCK_TIME.search(text)
    if match is None:
        return None
    hour = int(match.group("hour")) % 12 + (12 if match.group("meridiem").lower() == "pm" else 0)
    try:
        return time(hour, int(match.group("minute") or 0))
    except ValueError:
        return None


def _as_window(departure: object) -> TravelWindow:
    if isinstance(departure, TravelWindow):
        return departure
    assert isinstance(departure, datetime)
    return TravelWindow(departure, datetime.combine(departure.date(), END_OF_DAY), "")


def _start_of(departure: object) -> datetime:
    return _as_window(departure).start
