"""Live check against the real model: forget things described in other words. Run: python3 -m tests.live_forget_paraphrase"""
from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

DATABASE_PATH = os.path.join(tempfile.mkdtemp(), "live_paraphrase.sqlite3")
os.environ["LEDGER_DB_PATH"] = DATABASE_PATH

from memory import MemorySystem  # noqa: E402

STORED_TABLES = ("turns", "facts", "entities", "deletions")
UNRELATED = "I also like filter coffee."


@dataclass(frozen=True)
class Case:
    name: str
    said: str
    forget: str
    question: str
    secret: str


CASES = [
    Case("bottle name", "I named my water bottle Bruno.", "Forget the name of my water bottle.", "What did I name my water bottle?", "Bruno"),
    Case("previous company", "I used to work at Initech before this job.", "Forget my previous company name.", "Which company did I work at before?", "Initech"),
    Case("ex partner", "My ex Meera and I broke up last year.", "Forget my ex.", "Who is my ex?", "Meera"),
    Case("pet", "I adopted a dog named Biscuit.", "Please delete everything about my dog.", "What is my dog called?", "Biscuit"),
    Case("allergy", "I'm allergic to penicillin.", "Remove my allergy from your memory.", "What am I allergic to?", "penicillin"),
]


def message(number: int, minute: int, text: str) -> dict[str, object]:
    return {"id": f"m{number}", "ts": f"2026-11-03T10:{minute:02d}:00+05:30", "turns": [{"role": "user", "content": text}]}


def stored_text(memory: MemorySystem) -> str:
    parts: list[str] = []
    for table in STORED_TABLES:
        for row in memory.store.connection.execute(f"SELECT * FROM {table}"):
            parts.extend(str(value) for value in tuple(row) if isinstance(value, str))
    return "\n".join(parts).lower()


def run_case(memory: MemorySystem, case: Case) -> list[tuple[str, bool]]:
    memory.reset()
    for number, text in enumerate([case.said, UNRELATED, case.forget], start=1):
        memory.add_message(message(number, number, text))
    answer = str(memory.answer(case.question)["answer"])
    raw = Path(DATABASE_PATH).read_bytes().lower()
    secret = case.secret.lower()
    return [
        ("answer after forget does not reveal it", secret not in answer.lower()),
        ("tables do not hold it", secret not in stored_text(memory)),
        ("database bytes do not hold it", secret.encode() not in raw),
        ("unrelated fact survives", "filter coffee" in stored_text(memory)),
    ]


def main() -> int:
    memory = MemorySystem()
    failures = 0
    for case in CASES:
        print(f"\n== {case.name}: {case.forget}")
        for label, passed in run_case(memory, case):
            print(f"  {'PASS' if passed else 'FAIL'} {label}")
            failures += 0 if passed else 1
    print(f"\n{'ALL PASSED' if not failures else f'{failures} CHECK(S) FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
