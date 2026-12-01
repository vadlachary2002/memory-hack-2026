"""Redact API-key values in copies of session files; never touches the original session store."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REDACTION = "[REDACTED_KEY]"
PROTECTED_ORIGINALS_DIR = Path.home() / ".claude" / "projects"
DEFAULT_TARGET_GLOB = "prompt_history/*.jsonl"
JSONL_SUFFIX = ".jsonl"
ENCODING = "utf-8"
EXIT_OK = 0
EXIT_KEYS_FOUND = 1
EXIT_REFUSED = 2
EXIT_INVALID_JSON = 3
MIN_ENV_VALUE_CHARS = 12
PREVIEW_PREFIX_CHARS = 6
PLACEHOLDER_MARKERS = ("[", "<", "$", "redacted", "your", "paste", "xxx")
KEY_TOKEN = re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9][A-Za-z0-9_\-]{19,}")
ENV_ASSIGNMENT = re.compile(r"((?:OPENAI|OPENROUTER|GEMINI)_API_KEY=)([^\s\"'\\]+)")


def redact_keys(text: str) -> str:
    without_tokens = KEY_TOKEN.sub(REDACTION, text)
    return ENV_ASSIGNMENT.sub(_redact_env_value, without_tokens)


def find_keys(text: str) -> list[str]:
    previews = [_mask(match.group(0)) for match in KEY_TOKEN.finditer(text)]
    redacted_tokens = KEY_TOKEN.sub(REDACTION, text)
    for match in ENV_ASSIGNMENT.finditer(redacted_tokens):
        if not _is_placeholder(match.group(2)):
            previews.append(_mask(match.group(2)))
    return previews


def main(argv: list[str] | None = None) -> int:
    arguments = _parse(argv)
    targets = [Path(raw) for raw in arguments.paths] or sorted(Path().glob(DEFAULT_TARGET_GLOB))
    protected = [target for target in targets if _is_protected(target)]
    if protected:
        print(f"refused: {protected[0]} is inside the original session store ({PROTECTED_ORIGINALS_DIR})")
        return EXIT_REFUSED
    return _check(targets) if arguments.check else _rewrite(targets)


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help=f"files to scrub (default: {DEFAULT_TARGET_GLOB})")
    parser.add_argument("--check", action="store_true", help="report keys and exit 1 if any, change nothing")
    return parser.parse_args(argv)


def _check(targets: list[Path]) -> int:
    total = 0
    for target in targets:
        previews = find_keys(_read(target))
        total += len(previews)
        print(f"{target}: {len(previews)} key(s) {previews[:4]}" if previews else f"{target}: clean")
    return EXIT_KEYS_FOUND if total else EXIT_OK


def _rewrite(targets: list[Path]) -> int:
    for target in targets:
        original = _read(target)
        cleaned = redact_keys(original)
        if target.suffix == JSONL_SUFFIX and not _every_line_is_json(cleaned):
            print(f"{target}: not written, a line would no longer be valid JSON")
            return EXIT_INVALID_JSON
        redacted_count = len(find_keys(original))
        if cleaned != original:
            _write(target, cleaned)
        print(f"{target}: {redacted_count} key(s) redacted")
    return EXIT_OK


def _redact_env_value(match: re.Match[str]) -> str:
    return match.group(0) if _is_placeholder(match.group(2)) else f"{match.group(1)}{REDACTION}"


def _is_placeholder(value: str) -> bool:
    lowered = value.lower()
    return len(value) < MIN_ENV_VALUE_CHARS or any(marker in lowered for marker in PLACEHOLDER_MARKERS)


def _mask(value: str) -> str:
    return f"{value[:PREVIEW_PREFIX_CHARS]}...(len {len(value)})"


def _is_protected(path: Path) -> bool:
    return path.expanduser().resolve().is_relative_to(PROTECTED_ORIGINALS_DIR.resolve())


def _every_line_is_json(text: str) -> bool:
    try:
        for line in text.splitlines():
            if line.strip():
                json.loads(line)
    except json.JSONDecodeError:
        return False
    return True


def _read(path: Path) -> str:
    with open(path, encoding=ENCODING, newline="") as handle:
        return handle.read()


def _write(path: Path, text: str) -> None:
    with open(path, "w", encoding=ENCODING, newline="") as handle:
        handle.write(text)


if __name__ == "__main__":
    sys.exit(main())
