"""Live check against the real model: say a salary, ask, forget it, ask again. Run: python3 -m tests.live_forget_salary"""
from __future__ import annotations

import os
import sys
import tempfile

os.environ.setdefault("LEDGER_DB_PATH", os.path.join(tempfile.mkdtemp(), "live.sqlite3"))

from memory import MemorySystem  # noqa: E402

SECRET = "24 lakh"
QUESTION = "What is my salary?"
STEPS = [
    ("m1", "2026-11-03T10:00:00+05:30", "My salary is 24 lakh per year at Zentrix."),
    ("m2", "2026-11-03T10:05:00+05:30", "I also like filter coffee."),
    ("m3", "2026-11-03T10:10:00+05:30", "Forget my salary."),
]


def main() -> int:
    memory = MemorySystem()
    memory.reset()
    memory.add_message({"id": STEPS[0][0], "ts": STEPS[0][1], "turns": [{"role": "user", "content": STEPS[0][2]}]})
    memory.add_message({"id": STEPS[1][0], "ts": STEPS[1][1], "turns": [{"role": "user", "content": STEPS[1][2]}]})
    before = memory.answer(QUESTION)
    print("BEFORE forget:", before["answer"])
    memory.add_message({"id": STEPS[2][0], "ts": STEPS[2][1], "turns": [{"role": "user", "content": STEPS[2][2]}]})
    after = memory.answer(QUESTION)
    print("AFTER forget: ", after["answer"])
    raw = memory.store.connection.execute("SELECT group_concat(text, ' | ') FROM turns").fetchone()[0] or ""
    facts = memory.store.connection.execute("SELECT group_concat(object_text || ' ' || quote, ' | ') FROM facts").fetchone()[0] or ""
    print("turns:", raw)
    print("facts:", facts)
    checks = {
        "remembered before forget": SECRET in before["answer"],
        "answer after forget hides the value": SECRET not in after["answer"],
        "turns no longer hold the value": SECRET not in raw,
        "facts no longer hold the value": SECRET not in facts,
    }
    for name, passed in checks.items():
        print(("PASS " if passed else "FAIL ") + name)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
