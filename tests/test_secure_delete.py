from __future__ import annotations

import glob
import os
import tempfile
import unittest
from unittest import mock

from ledger.ingest import Ingestor
from ledger.llm import LlmClient
from ledger.store import LedgerStore

FORGOTTEN_NAME = "Zentrix"


def _message(message_id: str, timestamp: str, text: str) -> dict[str, object]:
    return {"id": message_id, "ts": timestamp, "type": "chat", "turns": [{"role": "user", "content": text}]}


def _all_database_bytes(database_path: str) -> bytes:
    contents = []
    for path in glob.glob(f"{database_path}*"):
        with open(path, "rb") as database_file:
            contents.append(database_file.read())
    return b"".join(contents)


class SecureDeleteTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.database_path = os.path.join(self.directory.name, "ledger.db")
        self.store = LedgerStore(self.database_path)
        self.ingestor = Ingestor(self.store, LlmClient(self.store, lambda *args, **kwargs: "", "fake-model"))
        self.ingestor.reset()

    def tearDown(self) -> None:
        self.store.close()
        self.directory.cleanup()

    def _remember_then_forget(self) -> None:
        self.ingestor.add_message(
            _message("m1", "2026-11-02T22:35:00+05:30", f"Random thing - I've been looking at a job offer from {FORGOTTEN_NAME}. Keep it between us for now.")
        )
        self.ingestor.add_message(_message("m2", "2026-11-03T21:15:00+05:30", "Actually forget what I told you about the job offer. Please don't keep that anywhere."))

    def test_connection_pragmas(self) -> None:
        self.assertEqual(self.store.connection.execute("PRAGMA secure_delete").fetchone()[0], 1)
        self.assertEqual(self.store.connection.execute("PRAGMA journal_mode").fetchone()[0].lower(), "delete")

    def test_name_is_on_disk_before_forget(self) -> None:
        self.ingestor.add_message(_message("m1", "2026-11-02T22:35:00+05:30", f"Random thing - I've been looking at a job offer from {FORGOTTEN_NAME}."))
        self.assertIn(FORGOTTEN_NAME.encode(), _all_database_bytes(self.database_path))

    def test_deleted_rows_are_overwritten_on_disk(self) -> None:
        self.store.connection.execute("CREATE TABLE scratch (note TEXT)")
        self.store.connection.execute("INSERT INTO scratch VALUES (?)", (f"{FORGOTTEN_NAME} offer details " * 20,))
        self.assertIn(FORGOTTEN_NAME.encode(), _all_database_bytes(self.database_path))
        self.store.connection.execute("DELETE FROM scratch")
        self.assertNotIn(FORGOTTEN_NAME.encode(), _all_database_bytes(self.database_path))

    def test_every_forget_vacuums_the_database(self) -> None:
        with mock.patch.object(self.store, "vacuum", wraps=self.store.vacuum) as vacuum_spy:
            self._remember_then_forget()
        self.assertEqual(vacuum_spy.call_count, 1)

    def test_name_is_absent_from_database_bytes_after_forget(self) -> None:
        self._remember_then_forget()
        self.assertNotIn(FORGOTTEN_NAME.encode(), _all_database_bytes(self.database_path))
        self.assertNotIn(FORGOTTEN_NAME.lower().encode(), _all_database_bytes(self.database_path).lower())


if __name__ == "__main__":
    unittest.main()
