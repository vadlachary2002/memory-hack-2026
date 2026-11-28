"""Prove a forgotten name is gone from the database bytes inside a running container."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

BASE_URL = os.environ.get("CONTAINER_URL", "http://localhost:8000")
COMPOSE_SERVICE = "memory"
DATABASE_GLOB = "/tmp/ledger.sqlite3*"
FORGOTTEN_NAME = "Qwertyland"
REQUEST_TIMEOUT_SECONDS = 90
REACHABLE_TIMEOUT_SECONDS = 2
EXIT_OK = 0
EXIT_LEAK = 1
EXIT_UNREACHABLE = 2
OFFER_TIME = "2026-11-02T22:35:00+05:30"
FORGET_TIME = "2026-11-03T21:15:00+05:30"
OFFER_TEXT = f"Random thing - I've been looking at a job offer from {FORGOTTEN_NAME}. Keep it between us for now."
FORGET_TEXT = "Actually forget what I told you about the job offer. Please don't keep that anywhere."
QUESTION = "Which company made me a job offer?"


def is_reachable() -> bool:
    try:
        with urllib.request.urlopen(f"{BASE_URL}/health", timeout=REACHABLE_TIMEOUT_SECONDS) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def count_in_database(name: str) -> int:
    command = f"cat {DATABASE_GLOB} 2>/dev/null | grep -a -i -c {name} || true"
    finished = subprocess.run(
        ["docker", "compose", "exec", "-T", COMPOSE_SERVICE, "sh", "-c", command], capture_output=True, text=True, check=False
    )
    return int((finished.stdout.strip() or "0").splitlines()[-1])


def run_check() -> tuple[int, int, str]:
    _post("/reset", {})
    _post("/message", {"message": _chat("m_forget_1", OFFER_TIME, OFFER_TEXT)})
    before = count_in_database(FORGOTTEN_NAME)
    _post("/message", {"message": _chat("m_forget_2", FORGET_TIME, FORGET_TEXT)})
    after = count_in_database(FORGOTTEN_NAME)
    answer = str(_post("/answer", {"question": QUESTION}).get("answer", ""))
    return before, after, answer


def main() -> int:
    if not is_reachable():
        print(f"no container answering on {BASE_URL}; start it with: docker compose up --build -d")
        return EXIT_UNREACHABLE
    before, after, answer = run_check()
    print(f"database bytes mentioning the name: before forget={before}, after forget={after}")
    print(f"answer to {QUESTION!r}: {answer!r}")
    if before == 0:
        print("INCONCLUSIVE: the name was not visible before the forget, so the check proves nothing")
        return EXIT_LEAK
    if after or FORGOTTEN_NAME.lower() in answer.lower():
        print("LEAK: the forgotten name is still reachable")
        return EXIT_LEAK
    print("OK: the forgotten name is gone from the database bytes and from the answer")
    return EXIT_OK


def _chat(message_id: str, timestamp: str, text: str) -> dict[str, object]:
    return {"id": message_id, "ts": timestamp, "type": "chat", "turns": [{"role": "user", "content": text}]}


def _post(path: str, body: dict[str, object]) -> dict[str, object]:
    request = urllib.request.Request(
        f"{BASE_URL}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        return json.loads(response.read())


if __name__ == "__main__":
    sys.exit(main())
