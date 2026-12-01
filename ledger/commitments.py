from __future__ import annotations

import re
from dataclasses import dataclass, field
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
THIS_WEEK = re.compile(r"(?i)\bthis\s+week\b")
WEEKDAY_NEXT_WEEK = re.compile(rf"(?i)\b(?P<day>{WEEKDAY_PATTERN})\s+next\s+week\b")
IN_DAYS = re.compile(r"(?i)\bin\s+(?P<count>\d{1,3})\s+days?\b")
ORDINAL_DAY = re.compile(r"(?i)\b(?P<day>\d{1,2})(?:st|nd|rd|th)\b")
CLOCK_24_HOUR = re.compile(r"\b(?P<hour>[01]?\d|2[0-3]):(?P<minute>[0-5]\d)\b")
DATE_ONLY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
NEXT_MODIFIER = "next"
DAYS_PER_WEEK = 7
SATURDAY_INDEX = 5
START_OF_DAY = time(0, 0)
ONE_DAY = timedelta(days=1)
DEFAULT_EVENT_LENGTH = timedelta(hours=1)
MAX_DAYS_IN_PAST = 60
ISO_MINUTE_LENGTH = 16
TravelSource = str | tuple[str, str | None]


@dataclass(frozen=True)
class TravelWindow:
    start: datetime
    end: datetime
    label: str


@dataclass(frozen=True)
class TravelPlans:
    windows: list[TravelWindow] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)
    undated: list[str] = field(default_factory=list)
    busy: list[TravelWindow] = field(default_factory=list)


def travel_plans(commitments: list[tuple[str, str | None]], fallback_year: int) -> TravelPlans:
    windows: list[TravelWindow] = []
    unreadable: list[str] = []
    undated: list[str] = []
    busy: list[TravelWindow] = []
    for text, recorded_at in commitments:
        if ISO_TIMESTAMP.search(text):
            continue
        if not _is_travel(text):
            busy_window = _busy_window(text, _reference(recorded_at), fallback_year)
            if busy_window is not None:
                busy.append(busy_window)
            continue
        window = _window_in(text, _reference(recorded_at), fallback_year)
        if window is not None:
            windows.append(window)
        elif _mentions_a_date(text):
            unreadable.append(text.strip())
        else:
            undated.append(text.strip())
    return TravelPlans(windows, unreadable, undated, busy)


def question_days(text: str, now: str | None) -> tuple[date, date] | None:
    """The days a question is about ("this week", "Saturday", "on the 14th"), resolved against now."""
    reference = _reference(now)
    if reference is None:
        return None
    if THIS_WEEK.search(text):
        today = reference.date()
        return today, today + timedelta(days=DAYS_PER_WEEK - 1 - today.weekday())
    return _days_in(text, reference, reference.year)


def plan_start(text: str, recorded_at: str | None) -> datetime | None:
    """When a plan starts: an ISO timestamp if present, else the date and clock time named in the text."""
    stamp = ISO_TIMESTAMP.search(text)
    if stamp is not None:
        return _reference(text[stamp.start() : stamp.start() + ISO_MINUTE_LENGTH])
    reference = _reference(recorded_at)
    if reference is None:
        return None
    window = _window_in(text, reference, reference.year)
    return window.start if window else None


def _busy_window(text: str, reference: datetime | None, fallback_year: int) -> TravelWindow | None:
    clock = _clock_in(text)
    window = _window_in(text, reference, fallback_year) if clock is not None else None
    if window is None:
        return None
    return TravelWindow(window.start, window.start + DEFAULT_EVENT_LENGTH, text.strip())


def _mentions_a_date(text: str) -> bool:
    cues = (
        DAY_THEN_MONTH, MONTH_THEN_DAY, ORDINAL_DAY, TOMORROW, TODAY, DAY_AFTER_TOMORROW, THIS_WEEKEND, NEXT_WEEK,
        WEEKDAY_REFERENCE, IN_DAYS, ISO_DATE,
    )
    return any(cue.search(text) for cue in cues)


def travel_departures(commitment_texts: list[TravelSource], year: int, now: str | None = None) -> list[TravelWindow]:
    windows: list[TravelWindow] = []
    for item in commitment_texts:
        text, recorded_at = (item, None) if isinstance(item, str) else item
        if not _is_travel(text) or ISO_TIMESTAMP.search(text):
            continue
        window = _window_in(text, _anchor(recorded_at, now, year), year)
        if window is not None:
            windows.append(window)
    return windows


def event_span(start: object, end: object) -> tuple[datetime, datetime] | None:
    first = _moment(start)
    if first is None:
        return None
    first_at, first_is_date = first
    if not end:
        return first_at, first_at + (ONE_DAY if first_is_date else DEFAULT_EVENT_LENGTH)
    last = _moment(end)
    if last is None:
        return None
    last_at, last_is_date = last
    return first_at, last_at + (ONE_DAY if last_is_date else timedelta(0))


def clashing_window(span: tuple[datetime, datetime], windows: list[TravelWindow]) -> TravelWindow | None:
    event_start, event_end = span
    for window in windows:
        if event_start < window.end and event_end > window.start:
            return window
    return None


def clashing_departure(start: object, end: object, departures: list[object]) -> datetime | None:
    windows = [_as_window(departure) for departure in departures]
    span = event_span(start, end)
    if span is None:
        return windows[0].start if windows else None
    window = clashing_window(span, windows)
    return window.start if window else None


def _moment(value: object) -> tuple[datetime, bool] | None:
    text = str(value).strip()
    try:
        return datetime.fromisoformat(text).replace(tzinfo=None), bool(DATE_ONLY.match(text))
    except ValueError:
        return None


def looks_like_travel(text: str) -> bool:
    return _is_travel(text)


def _is_travel(text: str) -> bool:
    return bool(TRAVEL_WORDS.search(text) or FLIGHT_CODE.search(text))


def _reference(recorded_at: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(recorded_at).replace(tzinfo=None) if recorded_at else None
    except ValueError:
        return None


def _anchor(recorded_at: str | None, now: str | None, year: int) -> datetime:
    return _reference(recorded_at) or _reference(now) or datetime(year, 1, 1)


def _window_in(text: str, reference: datetime | None, fallback_year: int) -> TravelWindow | None:
    days = _days_in(text, reference, fallback_year)
    if days is None:
        return None
    first_day, last_day = days
    start = datetime.combine(first_day, _clock_in(text) or START_OF_DAY)
    return TravelWindow(start, datetime.combine(last_day + ONE_DAY, START_OF_DAY), text.strip())


def _days_in(text: str, reference: datetime | None, fallback_year: int) -> tuple[date, date] | None:
    absolute = _absolute_days(text, reference.year if reference else fallback_year)
    if absolute is not None:
        return _rolled_forward(absolute, reference)
    if reference is None:
        return None
    return _ordinal_day(text, reference.date()) or _relative_days(text, reference.date())


def _rolled_forward(days: tuple[date, date], reference: datetime | None) -> tuple[date, date]:
    if reference is None or days[0] >= reference.date() - timedelta(days=MAX_DAYS_IN_PAST):
        return days
    try:
        return days[0].replace(year=days[0].year + 1), days[1].replace(year=days[1].year + 1)
    except ValueError:
        return days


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


def _ordinal_day(text: str, today: date) -> tuple[date, date] | None:
    match = ORDINAL_DAY.search(text)
    if match is None:
        return None
    try:
        return _single(today.replace(day=int(match.group("day"))))
    except ValueError:
        return None


def _relative_days(text: str, today: date) -> tuple[date, date] | None:
    if DAY_AFTER_TOMORROW.search(text):
        return _single(today + timedelta(days=2))
    if TOMORROW.search(text):
        return _single(today + ONE_DAY)
    if TODAY.search(text):
        return _single(today)
    in_days = IN_DAYS.search(text)
    if in_days:
        return _single(today + timedelta(days=int(in_days.group("count"))))
    if THIS_WEEKEND.search(text):
        saturday = today + timedelta(days=(SATURDAY_INDEX - today.weekday()) % DAYS_PER_WEEK)
        return saturday, saturday + ONE_DAY
    weekday_next_week = WEEKDAY_NEXT_WEEK.search(text)
    if weekday_next_week:
        return _single(_next_monday(today) + timedelta(days=WEEKDAYS.index(weekday_next_week.group("day").lower())))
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
    if match is not None:
        hour = int(match.group("hour")) % 12 + (12 if match.group("meridiem").lower() == "pm" else 0)
        return _time_of(hour, int(match.group("minute") or 0))
    twenty_four = CLOCK_24_HOUR.search(text)
    return _time_of(int(twenty_four.group("hour")), int(twenty_four.group("minute"))) if twenty_four else None


def _time_of(hour: int, minute: int) -> time | None:
    try:
        return time(hour, minute)
    except ValueError:
        return None


def _as_window(departure: object) -> TravelWindow:
    if isinstance(departure, TravelWindow):
        return departure
    assert isinstance(departure, datetime)
    return TravelWindow(departure, datetime.combine(departure.date() + ONE_DAY, START_OF_DAY), "")
