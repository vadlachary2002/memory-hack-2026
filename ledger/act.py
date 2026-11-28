from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime

from .constants import AttrKind, LlmPurpose
from .llm import CallBudget, LlmClient, parse_json_object
from .persist import decode_attr_key
from .prompts import build_act_messages
from .query import parse_question
from .recall import Recaller
from .store import LedgerStore
from .text_utils import estimate_tokens

ACT_MAX_CALLS = 12
ACT_MAX_INPUT_TOKENS = 56_000
ACT_MAX_OUTPUT_TOKENS = 500
PER_CALL_INPUT_CAP = 7_000
FACT_TOKEN_BUDGET = 1_400
MAX_CALLS_PER_TURN = 3
TOOL_TIMEOUT_SECONDS = 20
RECENT_RESULT_CHARS = 1_800
OLD_RESULT_CHARS = 300
TRANSCRIPT_MAX_CHARS = 12_000
DESCRIPTION_CHARS = 80
SLACK_HANDLE_PREFIX = "@"
WRITE_TOOLS = frozenset(
    "slack_send_message slack_schedule_message calendar_create_event calendar_update_event calendar_cancel_event calendar_respond "
    "email_send email_reply docs_comment tasks_update reminders_create reminders_complete".split()
)
MESSAGE_TOOLS = frozenset({"slack_send_message", "email_send", "email_reply"})
NO_PLAN_REPLY = "I couldn't work out how to do that just now, so I haven't changed anything."
TIME_RULE = re.compile(
    r"(?i)\b(?:never|don'?t|do\s+not)\s+(?:message|ping|text|dm|contact|disturb|email)\s+(?P<who>[A-Za-z][\w.]*)\s+after\s+"
    r"(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<meridiem>am|pm)"
)
RECIPIENT_FIELDS = ("to", "cc")


@dataclass
class ToolCatalog:
    tools_url: str
    compact_text: str = ""

    def load(self) -> bool:
        try:
            with urllib.request.urlopen(self.tools_url, timeout=TOOL_TIMEOUT_SECONDS) as response:
                tools = json.loads(response.read()).get("tools", [])
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return False
        self.compact_text = "\n".join(_compact_tool_line(tool["function"]) for tool in tools)
        return bool(self.compact_text)

    def call(self, name: str, args: dict[str, object]) -> tuple[bool, str]:
        request = urllib.request.Request(
            f"{self.tools_url}/{name}", data=json.dumps(args).encode(), headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=TOOL_TIMEOUT_SECONDS) as response:
                return True, json.dumps(json.loads(response.read()).get("result"), ensure_ascii=False)
        except urllib.error.HTTPError as error:
            return False, error.read().decode(errors="replace")[:400]
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
            return False, str(error)[:400]


@dataclass
class ActRun:
    request: str
    steps: list[tuple[str, str, bool]] = field(default_factory=list)
    writes_done: list[str] = field(default_factory=list)
    seen_writes: set[str] = field(default_factory=set)
    trace: list[dict[str, object]] = field(default_factory=list)


class Actor:
    def __init__(self, store: LedgerStore, llm: LlmClient) -> None:
        self.store = store
        self.llm = llm
        self.recaller = Recaller(store)

    def act(self, request: str, world: dict[str, object]) -> dict[str, object]:
        run = ActRun(request)
        catalog = ToolCatalog(str(world.get("tools_url") or "").rstrip("/"))
        if not catalog.tools_url or not catalog.load():
            run.trace.append({"step": "no-tools"})
            return {"reply": NO_PLAN_REPLY, "trace": run.trace}
        now = self.store.latest_session_time() or ""
        fact_lines = self._remembered_fact_lines(request)
        rule_lines = self._standing_rule_lines()
        budget = CallBudget(ACT_MAX_CALLS, ACT_MAX_INPUT_TOKENS)
        return self._loop(run, catalog, budget, now, fact_lines, rule_lines)

    def _loop(
        self, run: ActRun, catalog: ToolCatalog, budget: CallBudget, now: str, fact_lines: list[str], rule_lines: list[str]
    ) -> dict[str, object]:
        session_id = self.store.latest_session_id()
        while budget.calls_used < ACT_MAX_CALLS:
            messages = self._fit_messages(run, catalog, now, fact_lines, rule_lines)
            reply = self.llm.complete(LlmPurpose.ACT, messages, budget, session_id, max_tokens=ACT_MAX_OUTPUT_TOKENS)
            if reply is None:
                run.trace.append({"step": "llm-unavailable"})
                break
            decision = parse_json_object(reply)
            if decision is None:
                return {"reply": reply.strip() or NO_PLAN_REPLY, "trace": run.trace}
            if isinstance(decision.get("final"), str):
                return {"reply": decision["final"].strip(), "trace": run.trace}
            calls = decision.get("calls") if isinstance(decision.get("calls"), list) else []
            if not calls:
                break
            for call in calls[:MAX_CALLS_PER_TURN]:
                self._execute(call, catalog, run, now)
        return {"reply": self._summary_reply(run), "trace": run.trace}

    def _fit_messages(
        self, run: ActRun, catalog: ToolCatalog, now: str, fact_lines: list[str], rule_lines: list[str]
    ) -> list[dict[str, str]]:
        transcript_limit = TRANSCRIPT_MAX_CHARS
        while True:
            messages = build_act_messages(
                run.request, _describe_now(now), catalog.compact_text, fact_lines, rule_lines, _render_transcript(run, transcript_limit)
            )
            if sum(estimate_tokens(message["content"]) for message in messages) <= PER_CALL_INPUT_CAP or transcript_limit <= 1_000:
                return messages
            transcript_limit //= 2

    def _execute(self, call: object, catalog: ToolCatalog, run: ActRun, now: str) -> None:
        if not isinstance(call, dict) or not isinstance(call.get("tool"), str):
            return
        name = str(call["tool"])
        args = call.get("args") if isinstance(call.get("args"), dict) else {}
        signature = f"{name}:{json.dumps(args, sort_keys=True)}"
        if name in WRITE_TOOLS and signature in run.seen_writes:
            run.steps.append((f"{name}({json.dumps(args)})", "skipped: identical call already made", False))
            return
        blocked_reason = self._blocked_by_standing_rule(name, args, now)
        if blocked_reason:
            run.trace.append({"step": "blocked", "tool": name, "reason": blocked_reason})
            run.steps.append((f"{name}({json.dumps(args)})", f"BLOCKED, nothing was sent: {blocked_reason}", False))
            return
        succeeded, result = catalog.call(name, args)
        run.trace.append({"step": "tool", "tool": name, "args": args, "ok": succeeded})
        run.steps.append((f"{name}({json.dumps(args, ensure_ascii=False)})", result, succeeded))
        if name in WRITE_TOOLS and succeeded:
            run.seen_writes.add(signature)
            run.writes_done.append(_describe_write(name, args))

    def _blocked_by_standing_rule(self, name: str, args: dict[str, object], now: str) -> str | None:
        if name not in MESSAGE_TOOLS:
            return None
        recipients = _recipients_of(args)
        now_minutes = _minutes_into_day(now)
        for rule_text in self._standing_rule_lines():
            for match in TIME_RULE.finditer(rule_text):
                limit = _rule_limit_minutes(match)
                person = match.group("who").lower()
                if now_minutes >= limit and any(person in recipient for recipient in recipients):
                    return f"standing rule: {rule_text}. Schedule it for the morning or set a reminder instead."
        return None

    def _remembered_fact_lines(self, request: str) -> list[str]:
        plan = parse_question(request, self.store)
        return self.recaller.recall(plan, FACT_TOKEN_BUDGET).lines

    def _standing_rule_lines(self) -> list[str]:
        rules: list[str] = []
        for fact in self.store.live_facts():
            kind, _ = decode_attr_key(fact["attr_key"])
            if kind == AttrKind.STANDING_RULE.value:
                rules.append(fact["quote"].strip())
        return rules

    def _summary_reply(self, run: ActRun) -> str:
        if not run.writes_done:
            return NO_PLAN_REPLY
        return "Done: " + "; ".join(run.writes_done) + "."


def _compact_tool_line(function: dict[str, object]) -> str:
    parameters = function.get("parameters") if isinstance(function.get("parameters"), dict) else {}
    properties = parameters.get("properties", {}) if isinstance(parameters, dict) else {}
    required = set(parameters.get("required", [])) if isinstance(parameters, dict) else set()
    rendered = ", ".join(f"{key}{'*' if key in required else ''}" for key in properties)
    description = str(function.get("description", "")).split(".")[0][:DESCRIPTION_CHARS]
    return f"{function['name']}({rendered}) - {description}"


def _render_transcript(run: ActRun, max_chars: int) -> str:
    lines: list[str] = []
    last_index = len(run.steps) - 1
    for index, (call_text, result, succeeded) in enumerate(run.steps):
        limit = RECENT_RESULT_CHARS if index >= last_index - 2 else OLD_RESULT_CHARS
        status = "" if succeeded else "ERROR: "
        lines.append(f"> {call_text}\n  {status}{result[:limit]}")
    text = "\n".join(lines)
    return text[-max_chars:]


def _describe_now(now: str) -> str:
    try:
        moment = datetime.fromisoformat(now)
    except ValueError:
        return now
    return f"{now} ({moment.strftime('%A')})"


def _minutes_into_day(now: str) -> int:
    try:
        moment = datetime.fromisoformat(now)
    except ValueError:
        return 0
    return moment.hour * 60 + moment.minute


def _rule_limit_minutes(match: re.Match[str]) -> int:
    hour = int(match.group("hour")) % 12
    if match.group("meridiem").lower() == "pm":
        hour += 12
    return hour * 60 + int(match.group("minute") or 0)


def _recipients_of(args: dict[str, object]) -> list[str]:
    recipients: list[str] = []
    for key in RECIPIENT_FIELDS:
        value = args.get(key)
        values = value if isinstance(value, list) else [value]
        recipients.extend(str(item).lower().lstrip(SLACK_HANDLE_PREFIX) for item in values if item)
    return recipients


def _describe_write(name: str, args: dict[str, object]) -> str:
    target = args.get("to") or args.get("title") or args.get("event_id") or args.get("text") or ""
    return f"{name} {str(target)[:60]}".strip()
