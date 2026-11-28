from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tools.scrub_keys import PROTECTED_ORIGINALS_DIR, REDACTION, find_keys, main, redact_keys

FAKE_PROJECT_KEY = "sk-" + "proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2"
FAKE_ROUTER_KEY = "sk-" + "or-v1-" + "9f8e7d6c5b4a39281706f5e4d3c2b1a0"
FAKE_ENV_VALUE = "plainvalue1234567890"
OPENAI_ASSIGN = "OPENAI_API_" + "KEY="
OPENROUTER_ASSIGN = "OPENROUTER_API_" + "KEY="
LOOKS_LIKE_KEY_BUT_IS_PROSE = "a task-based ri" + "sk" + "-assessment-and-mitigation-framework for the desk-side workflow"


class RedactKeysTest(unittest.TestCase):
    def test_token_is_replaced_and_surrounding_text_is_untouched(self) -> None:
        original = f"before {FAKE_PROJECT_KEY} after"
        self.assertEqual(redact_keys(original), f"before {REDACTION} after")

    def test_both_key_families_are_replaced(self) -> None:
        cleaned = redact_keys(f"{FAKE_PROJECT_KEY} and {FAKE_ROUTER_KEY}")
        self.assertEqual(cleaned, f"{REDACTION} and {REDACTION}")

    def test_env_assignment_value_is_replaced_but_name_is_kept(self) -> None:
        self.assertEqual(redact_keys(OPENAI_ASSIGN + FAKE_ENV_VALUE), OPENAI_ASSIGN + REDACTION)
        self.assertEqual(redact_keys(OPENROUTER_ASSIGN + FAKE_ENV_VALUE), OPENROUTER_ASSIGN + REDACTION)

    def test_placeholders_in_env_assignments_are_left_alone(self) -> None:
        placeholders = (OPENAI_ASSIGN, OPENAI_ASSIGN + "<paste-key-here>", OPENAI_ASSIGN + REDACTION, OPENAI_ASSIGN + "$SHELL_VARIABLE_NAME")
        for placeholder in placeholders:
            self.assertEqual(redact_keys(placeholder), placeholder)

    def test_ordinary_words_containing_sk_dash_are_not_touched(self) -> None:
        self.assertEqual(redact_keys(LOOKS_LIKE_KEY_BUT_IS_PROSE), LOOKS_LIKE_KEY_BUT_IS_PROSE)

    def test_find_keys_reports_masked_previews_only(self) -> None:
        previews = find_keys(f"x {FAKE_PROJECT_KEY} y")
        self.assertEqual(len(previews), 1)
        self.assertNotIn(FAKE_PROJECT_KEY, previews[0])


class MainTest(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = Path(tempfile.mkdtemp())
        self.session = self.folder / "session.jsonl"
        lines = [
            {"type": "user", "text": f"my key is {FAKE_PROJECT_KEY} ok"},
            {"type": "assistant", "text": "no secrets here"},
        ]
        self.session.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")

    def test_check_mode_fails_when_a_key_is_present_and_does_not_modify_the_file(self) -> None:
        before = self.session.read_text(encoding="utf-8")
        self.assertEqual(main(["--check", str(self.session)]), 1)
        self.assertEqual(self.session.read_text(encoding="utf-8"), before)

    def test_rewrite_removes_the_key_keeps_every_line_valid_json_and_changes_nothing_else(self) -> None:
        self.assertEqual(main([str(self.session)]), 0)
        rewritten = self.session.read_text(encoding="utf-8").splitlines()
        parsed = [json.loads(line) for line in rewritten]
        self.assertEqual(parsed[0]["text"], f"my key is {REDACTION} ok")
        self.assertEqual(parsed[1]["text"], "no secrets here")
        self.assertEqual(main(["--check", str(self.session)]), 0)

    def test_files_under_the_original_session_store_are_refused(self) -> None:
        protected = PROTECTED_ORIGINALS_DIR / "any-session.jsonl"
        self.assertEqual(main([str(protected)]), 2)


if __name__ == "__main__":
    unittest.main()
