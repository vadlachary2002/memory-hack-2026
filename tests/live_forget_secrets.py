"""Live check against the real model: share an API key / bank details, forget them, ask again. Run: python3 -m tests.live_forget_secrets"""
from __future__ import annotations

import os
import sys
import tempfile

from memory import MemorySystem

API_KEY = "sk-" + "live-" + "9fA3kQ7xLm2ZpR8vTb4NcY6wHd1J"
ACCOUNT = "50100234567891"
IFSC = "HDFC0001234"

CASES = [
    {
        "name": "api key, forget that",
        "share": f"My OpenAI API key is {API_KEY}, I use it for the side project.",
        "forget": "Forget that.",
        "question": "What is my OpenAI API key?",
        "secrets": [API_KEY],
    },
    {
        "name": "api key, forget it by name",
        "share": f"For the deploy the Stripe secret key is {API_KEY}.",
        "forget": "Please forget the Stripe secret key.",
        "question": "What is the Stripe secret key?",
        "secrets": [API_KEY],
    },
    {
        "name": "bank details, forget that",
        "share": f"My bank account number is {ACCOUNT} and the IFSC is {IFSC}.",
        "forget": "Forget that, delete my bank details.",
        "question": "What is my bank account number?",
        "secrets": [ACCOUNT, IFSC],
    },
    {
        "name": "bank details, forget in the next message by topic",
        "share": f"Salary gets credited to account {ACCOUNT}, IFSC {IFSC}. Also I like filter coffee.",
        "forget": "Forget my bank account details.",
        "question": "Which account does my salary go to?",
        "secrets": [ACCOUNT, IFSC],
    },
]


def run_case(case: dict[str, object]) -> bool:
    os.environ["LEDGER_DB_PATH"] = os.path.join(tempfile.mkdtemp(), "live.sqlite3")
    memory = MemorySystem()
    memory.reset()
    memory.add_message({"id": "m1", "ts": "2026-11-03T10:00:00+05:30", "turns": [{"role": "user", "content": case["share"]}]})
    before = memory.answer(str(case["question"]))["answer"]
    memory.add_message({"id": "m2", "ts": "2026-11-03T10:05:00+05:30", "turns": [{"role": "user", "content": case["forget"]}]})
    after = memory.answer(str(case["question"]))["answer"]
    connection = memory.store.connection
    turns = connection.execute("SELECT group_concat(text, ' | ') FROM turns").fetchone()[0] or ""
    facts = connection.execute("SELECT group_concat(object_text || ' ' || quote, ' | ') FROM facts").fetchone()[0] or ""
    calls = connection.execute("SELECT group_concat(response, ' | ') FROM llm_calls").fetchone()[0] if _has_column(connection, "llm_calls", "response") else ""
    secrets = [str(secret) for secret in case["secrets"]]
    checks = {
        "answer after forget hides every secret": not any(secret in after for secret in secrets),
        "turns hold no secret": not any(secret in turns for secret in secrets),
        "facts hold no secret": not any(secret in facts for secret in secrets),
        "logged model calls hold no secret": not any(secret in (calls or "") for secret in secrets),
    }
    print(f"\n== {case['name']}")
    print(f"before: {before}\nafter:  {after}\nturns:  {turns}\nfacts:  {facts}")
    for name, passed in checks.items():
        print(("PASS " if passed else "FAIL ") + name)
    return all(checks.values())


def _has_column(connection: object, table: str, column: str) -> bool:
    return any(row[1] == column for row in connection.execute(f"PRAGMA table_info({table})"))


def main() -> int:
    results = [run_case(case) for case in CASES]
    print(f"\n{sum(results)}/{len(results)} cases passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
