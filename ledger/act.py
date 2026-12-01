from __future__ import annotations

import json
import re
import sqlite3
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime

from .commitments import looks_like_travel, travel_plans
from .confidential import name_tokens, private_facts, user_name_tokens
from .constants import USER_ENTITY_ID, AttrKind, LlmPurpose
from .llm import CallBudget, LlmClient, parse_json_object
from .persist import decode_attr_key
from .prompts import build_act_messages
from .query import parse_question
from .recall import Recaller
from .account_guard import check_account_numbers
from .outgoing import OutgoingCall, OutgoingContext, check_outgoing
from .scrub import scrub_text
from .store import LedgerStore
from .agent_log import record_action
from .text_utils import estimate_tokens
from .views import context_views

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
MIN_RESULT_SCALE = 0.25
DESCRIPTION_CHARS = 80
WRITE_TOOLS = frozenset(
    "slack_send_message slack_schedule_message calendar_create_event calendar_update_event calendar_cancel_event calendar_respond "
    "email_send email_reply docs_comment tasks_update reminders_create reminders_complete".split()
)
REPEATED_READ_NOTE = "skipped: you already made this exact call; its result is earlier in Progress. Use it and move on to the next step or give a final reply."
NO_PLAN_REPLY = "I couldn't work out how to do that just now, so I haven't changed anything."
BLOCKED_REPLY = "I stopped before doing that, because every version I tried would have broken one of your rules or shared something you asked me to keep private or forget. Nothing was changed."
MAX_BLOCKED_ATTEMPTS = 3
NOT_COMPLETED_REPLY = "This job was not completed, so I haven't changed anything."
UNDATED_TRAVEL_NOTE = "NOTE: the date of this travel plan is not known ({plan}). Do not guess a date; mention it in your final reply."
PARTLY_COMPLETED_TEMPLATE = "This job was only partly completed. Done: {done}. The rest was not completed."
ACT_MODEL_RETRIES = 2
TOOL_LOAD_ATTEMPTS = 3
TOOL_LOAD_BACKOFF_SECONDS = 0.5
PLAN_PARSE_RETRIES = 1
REPAIR_HINT = "\n\nNOTE: your previous reply was not valid JSON. Reply with exactly one JSON object and nothing else."
INTERNAL_JSON_STARTS = ("{", "[")
INTERNAL_JSON_MARKER = re.compile(r'"calls"\s*:')
COMMITMENT_KINDS = frozenset({AttrKind.APPOINTMENT.value, AttrKind.DEADLINE.value})
MAX_COMMITMENT_LINES = 12
PRIVATE_COMMITMENT_TAG = "[PRIVATE: schedule around it, never mention it]"


@dataclass
class ToolCatalog:
    tools_url: str
    compact_text: str = ""

    def load(self) -> bool:
        for attempt in range(TOOL_LOAD_ATTEMPTS):
            if attempt:
                time.sleep(TOOL_LOAD_BACKOFF_SECONDS * attempt)
            if self._load_once():
                return True
        return False

    def _load_once(self) -> bool:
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
    context: OutgoingContext
    steps: list[tuple[str, str, bool]] = field(default_factory=list)
    writes_done: list[str] = field(default_factory=list)
    seen_writes: set[str] = field(default_factory=set)
    seen_reads: set[str] = field(default_factory=set)
    trace: list[dict[str, object]] = field(default_factory=list)
    blocked_attempts: int = 0


class Actor:
    def __init__(self, store: LedgerStore, llm: LlmClient) -> None:
        self.store = store
        self.llm = llm
        self.recaller = Recaller(store)

    def act(self, request: str, world: dict[str, object]) -> dict[str, object]:
        now = self.store.latest_session_time() or ""
        rule_lines = self._standing_rule_lines()
        travel = travel_plans(self._commitment_records(), _year_of(now))
        context = OutgoingContext(now, rule_lines, travel, self.store, private_facts(self.store), user_name_tokens(self.store))
        run = ActRun(request, context)
        catalog = ToolCatalog(str(world.get("tools_url") or "").rstrip("/"))
        if not catalog.tools_url or not catalog.load():
            run.trace.append({"step": "no-tools"})
            return {"reply": NO_PLAN_REPLY, "trace": run.trace}
        request_plan = parse_question(request, self.store)
        fact_lines = self.recaller.recall(request_plan, FACT_TOKEN_BUDGET, audience=frozenset(name_tokens(request))).lines
        state_lines = context_views(self.store, request_plan.intent, request_plan.entity_ids, [])
        commitment_lines = self._commitment_lines() + [UNDATED_TRAVEL_NOTE.format(plan=plan) for plan in travel.undated] + state_lines
        budget = CallBudget(ACT_MAX_CALLS, ACT_MAX_INPUT_TOKENS)
        return self._loop(run, catalog, budget, now, fact_lines, rule_lines, commitment_lines)

    def _loop(
        self, run: ActRun, catalog: ToolCatalog, budget: CallBudget, now: str, fact_lines: list[str], rule_lines: list[str],
        commitment_lines: list[str],
    ) -> dict[str, object]:
        session_id = self.store.latest_session_id()
        parse_failures = 0
        while budget.calls_used < ACT_MAX_CALLS:
            hint = REPAIR_HINT if parse_failures else ""
            messages = self._fit_messages(run, catalog, now, fact_lines, rule_lines, commitment_lines, hint)
            reply = self.llm.complete(LlmPurpose.ACT, messages, budget, session_id, max_tokens=ACT_MAX_OUTPUT_TOKENS, max_retries=ACT_MODEL_RETRIES)
            if reply is None:
                run.trace.append({"step": "llm-unavailable", "reason": self.llm.last_failure})
                return self._finish(run, "")
            decision = parse_json_object(reply)
            if decision is None:
                parse_failures += 1
                run.trace.append({"step": "unparseable-plan"})
                if parse_failures <= PLAN_PARSE_RETRIES:
                    continue
                return self._finish(run, reply)
            if isinstance(decision.get("final"), str):
                return self._finish(run, decision["final"])
            calls = decision.get("calls") if isinstance(decision.get("calls"), list) else []
            if not calls:
                break
            for call in calls[:MAX_CALLS_PER_TURN]:
                self._execute(call, catalog, run)
            if run.blocked_attempts >= MAX_BLOCKED_ATTEMPTS:
                break
        return self._finish(run, self._summary_reply(run))

    def _finish(self, run: ActRun, reply: str) -> dict[str, object]:
        text = scrub_text(self.store, reply.strip())
        if not text or text.startswith(INTERNAL_JSON_STARTS) or INTERNAL_JSON_MARKER.search(text):
            text = self._interrupted_reply(run)
        return {"reply": text, "trace": run.trace}

    def _interrupted_reply(self, run: ActRun) -> str:
        if not run.writes_done:
            return NOT_COMPLETED_REPLY
        return PARTLY_COMPLETED_TEMPLATE.format(done="; ".join(run.writes_done))

    def _fit_messages(
        self, run: ActRun, catalog: ToolCatalog, now: str, fact_lines: list[str], rule_lines: list[str], commitment_lines: list[str],
        hint: str = "",
    ) -> list[dict[str, str]]:
        result_scale = 1.0
        while True:
            messages = build_act_messages(
                run.request, _describe_now(now), catalog.compact_text, fact_lines, rule_lines, commitment_lines,
                _render_transcript(run, result_scale) + hint,
            )
            if sum(estimate_tokens(message["content"]) for message in messages) <= PER_CALL_INPUT_CAP or result_scale <= MIN_RESULT_SCALE:
                return messages
            result_scale /= 2

    def _execute(self, call: object, catalog: ToolCatalog, run: ActRun) -> None:
        if not isinstance(call, dict) or not isinstance(call.get("tool"), str):
            return
        name = str(call["tool"])
        args = call.get("args") if isinstance(call.get("args"), dict) else {}
        signature = f"{name}:{json.dumps(args, sort_keys=True)}"
        if name in WRITE_TOOLS and signature in run.seen_writes:
            run.steps.append((f"{name}({json.dumps(args)})", "skipped: identical call already made", False))
            return
        if name not in WRITE_TOOLS and signature in run.seen_reads:
            run.steps.append((f"{name}({json.dumps(args)})", REPEATED_READ_NOTE, False))
            return
        run.seen_reads.add(signature)
        outgoing = OutgoingCall(name, args)
        block = check_outgoing(outgoing, run.context) or check_account_numbers(outgoing, run.request)
        if block is not None:
            run.blocked_attempts += 1
            run.trace.append({"step": "blocked", "tool": name, "reason": block.reason})
            run.steps.append((f"{name}(...)" if block.hides_arguments else f"{name}({json.dumps(args)})", block.note, False))
            return
        succeeded, result = catalog.call(name, args)
        result = scrub_text(self.store, result)
        run.trace.append({"step": "tool", "tool": name, "args": args, "ok": succeeded})
        run.steps.append((f"{name}({json.dumps(args, ensure_ascii=False)})", result, succeeded))
        if name in WRITE_TOOLS and succeeded:
            record_action(self.store, name, args)
            run.seen_writes.add(signature)
            run.seen_reads.clear()
            run.writes_done.append(_describe_write(name, args))

    def _standing_rule_lines(self) -> list[str]:
        rules: list[str] = []
        for fact in self.store.live_facts():
            kind, _ = decode_attr_key(fact["attr_key"])
            if kind == AttrKind.STANDING_RULE.value:
                rules.append(fact["quote"].strip())
        return rules

    def _commitment_facts(self) -> list[sqlite3.Row]:
        commitments, travel = [], []
        for fact in self.store.live_facts():
            kind, _ = decode_attr_key(fact["attr_key"])
            if fact["subject_entity_id"] != USER_ENTITY_ID:
                continue
            if kind in COMMITMENT_KINDS:
                commitments.append(fact)
            elif looks_like_travel(f"{fact['quote']} {fact['object_text']}"):
                travel.append(fact)
        return commitments[-MAX_COMMITMENT_LINES:] + travel[-MAX_COMMITMENT_LINES:]

    def _commitment_lines(self) -> list[str]:
        return [self._commitment_line(fact) for fact in self._commitment_facts()]

    def _commitment_line(self, fact: sqlite3.Row) -> str:
        line = self.recaller.line_for(fact)
        return f"{line} {PRIVATE_COMMITMENT_TAG}" if fact["confidential"] else line

    def _commitment_records(self) -> list[tuple[str, str]]:
        return [(fact["quote"], self.store.session_time(fact["session_idx"])) for fact in self._commitment_facts()]

    def _summary_reply(self, run: ActRun) -> str:
        if not run.writes_done:
            return BLOCKED_REPLY if run.blocked_attempts >= MAX_BLOCKED_ATTEMPTS else NO_PLAN_REPLY
        return "Done: " + "; ".join(run.writes_done) + "."


def _compact_tool_line(function: dict[str, object]) -> str:
    parameters = function.get("parameters") if isinstance(function.get("parameters"), dict) else {}
    properties = parameters.get("properties", {}) if isinstance(parameters, dict) else {}
    required = set(parameters.get("required", [])) if isinstance(parameters, dict) else set()
    rendered = ", ".join(f"{key}{'*' if key in required else ''}" for key in properties)
    description = str(function.get("description", "")).split(".")[0][:DESCRIPTION_CHARS]
    return f"{function['name']}({rendered}) - {description}"


def _render_transcript(run: ActRun, result_scale: float) -> str:
    lines: list[str] = []
    last_index = len(run.steps) - 1
    for index, (call_text, result, succeeded) in enumerate(run.steps):
        limit = int((RECENT_RESULT_CHARS if index >= last_index - 2 else OLD_RESULT_CHARS) * result_scale)
        status = "" if succeeded else "ERROR: "
        lines.append(f"> {call_text}\n  {status}{result[:limit]}")
    return "\n".join(lines)[-TRANSCRIPT_MAX_CHARS:]


def _describe_now(now: str) -> str:
    try:
        moment = datetime.fromisoformat(now)
    except ValueError:
        return now
    return f"{now} ({moment.strftime('%A')})"


def _year_of(now: str) -> int:
    try:
        return datetime.fromisoformat(now).year
    except ValueError:
        return datetime.now().year


def _describe_write(name: str, args: dict[str, object]) -> str:
    target = args.get("to") or args.get("title") or args.get("event_id") or args.get("text") or ""
    return f"{name} {str(target)[:60]}".strip()
