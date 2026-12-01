from __future__ import annotations

import json
import secrets
import sqlite3
import threading
from collections.abc import Iterable
from datetime import datetime, timezone

from .constants import USER_CANONICAL_NAME, USER_ENTITY_ID, REDACTED_MARKER, EntityType, LlmPurpose, Tier
from .names import is_full_name, name_forms
from .schema import DDL, add_missing_fact_columns, connect, recreate_tables

SCRUB_SALT_BYTES = 16
MIN_TOPIC_OVERLAP = 2
LIVE_FACT_FILTER = "f.valid_to IS NULL AND f.erased_at IS NULL"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class LedgerStore:
    def __init__(self, path: str) -> None:
        self.lock = threading.RLock()
        self.connection = connect(path)
        self.connection.executescript(DDL)
        add_missing_fact_columns(self.connection)
        self._ensure_user_entity()

    def reset(self) -> None:
        with self.lock:
            recreate_tables(self.connection)
            self._ensure_user_entity()

    def _ensure_user_entity(self) -> None:
        row = self.connection.execute("SELECT id FROM entities WHERE id = ?", (USER_ENTITY_ID,)).fetchone()
        if row is None:
            self.connection.execute(
                "INSERT INTO entities (id, canonical_name, type) VALUES (?, ?, ?)",
                (USER_ENTITY_ID, USER_CANONICAL_NAME, EntityType.USER.value),
            )

    def begin_session(self, message_id: str, created_at: str) -> int:
        with self.lock:
            cursor = self.connection.execute(
                "INSERT OR IGNORE INTO sessions (message_id, created_at) VALUES (?, ?)", (message_id, created_at)
            )
            if cursor.rowcount:
                return int(cursor.lastrowid)
            row = self.connection.execute("SELECT id FROM sessions WHERE message_id = ?", (message_id,)).fetchone()
            return int(row["id"])

    def latest_session_time(self) -> str | None:
        row = self.connection.execute("SELECT created_at FROM sessions ORDER BY id DESC LIMIT 1").fetchone()
        return row["created_at"] if row else None

    def latest_session_id(self) -> int:
        row = self.connection.execute("SELECT MAX(id) AS id FROM sessions").fetchone()
        return int(row["id"] or 0)

    def next_turn_index(self, session_id: int) -> int:
        row = self.connection.execute("SELECT MAX(idx) AS idx FROM turns WHERE session_idx = ?", (session_id,)).fetchone()
        return 0 if row["idx"] is None else int(row["idx"]) + 1

    def add_turn(self, session_id: int, index: int, role: str, text: str) -> int:
        with self.lock:
            cursor = self.connection.execute(
                "INSERT OR REPLACE INTO turns (session_idx, idx, role, text) VALUES (?, ?, ?, ?)",
                (session_id, index, role, text),
            )
            return int(cursor.lastrowid)

    def get_turn(self, turn_id: int) -> sqlite3.Row | None:
        return self.connection.execute("SELECT * FROM turns WHERE id = ?", (turn_id,)).fetchone()

    def message_id_for_session(self, session_id: int) -> str:
        row = self.connection.execute("SELECT message_id FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return row["message_id"] if row else ""

    def session_time(self, session_id: int) -> str:
        row = self.connection.execute("SELECT created_at FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return row["created_at"] if row else ""

    def find_entities(self, name: str) -> list[sqlite3.Row]:
        needle = name.strip().lower()
        if not needle:
            return []
        matches = []
        for row in self.connection.execute("SELECT * FROM entities WHERE erased_at IS NULL"):
            names = {row["canonical_name"].lower(), *(alias.lower() for alias in json.loads(row["aliases_json"]))}
            if needle in names:
                matches.append(row)
        return matches

    def entities_mentioned_in(self, text: str) -> list[sqlite3.Row]:
        lowered = text.lower()
        mentioned = []
        for row in self.connection.execute("SELECT * FROM entities WHERE erased_at IS NULL AND id != ?", (USER_ENTITY_ID,)):
            names = [row["canonical_name"], *json.loads(row["aliases_json"])]
            if any(_contains_word(lowered, name.lower()) for name in names if len(name) > 1):
                mentioned.append(row)
        return mentioned

    def get_entity(self, entity_id: int) -> sqlite3.Row | None:
        return self.connection.execute("SELECT * FROM entities WHERE id = ?", (entity_id,)).fetchone()

    def all_entities(self) -> list[sqlite3.Row]:
        return list(self.connection.execute("SELECT * FROM entities WHERE erased_at IS NULL"))

    def upsert_entity(self, name: str, entity_type: EntityType, alias: str | None = None, role: str | None = None) -> int:
        with self.lock:
            matches = self.find_entities(name)
            if alias:
                matches = self.find_entities(alias) or matches
            if not matches and entity_type is EntityType.PERSON:
                linked = self._person_with_same_short_form(name, alias)
                if linked is not None:
                    self._promote_to_full_name(int(linked["id"]), name)
                    matches = [linked]
            if matches:
                entity_id = int(matches[0]["id"])
                self._merge_entity_labels(entity_id, name, alias, role)
                return entity_id
            cursor = self.connection.execute(
                "INSERT INTO entities (canonical_name, type, aliases_json, role_json) VALUES (?, ?, ?, ?)",
                (name.strip(), entity_type.value, json.dumps([alias] if alias else []), json.dumps([role] if role else [])),
            )
            return int(cursor.lastrowid)

    def _person_with_same_short_form(self, name: str, alias: str | None) -> sqlite3.Row | None:
        incoming = name_forms(name, alias)
        candidates = []
        for row in self.all_entities():
            if row["id"] == USER_ENTITY_ID:
                continue
            existing = name_forms(row["canonical_name"], *json.loads(row["aliases_json"]))
            if any(i_key == e_key and (i_short or e_short) for i_key, i_short in incoming for e_key, e_short in existing):
                candidates.append(row)
        return candidates[0] if len(candidates) == 1 else None

    def _promote_to_full_name(self, entity_id: int, incoming_name: str) -> None:
        row = self.get_entity(entity_id)
        canonical_is_short = any(is_short for _, is_short in name_forms(row["canonical_name"]))
        if not (canonical_is_short and is_full_name(incoming_name)):
            return
        aliases = json.loads(row["aliases_json"])
        if row["canonical_name"].lower() not in {alias.lower() for alias in aliases}:
            aliases.append(row["canonical_name"])
        self.connection.execute(
            "UPDATE entities SET canonical_name = ?, aliases_json = ? WHERE id = ?", (incoming_name.strip(), json.dumps(aliases), entity_id)
        )

    def add_alias(self, entity_id: int, alias: str) -> None:
        with self.lock:
            self._merge_entity_labels(entity_id, None, alias, None)

    def _merge_entity_labels(self, entity_id: int, name: str | None, alias: str | None, role: str | None) -> None:
        row = self.get_entity(entity_id)
        aliases = json.loads(row["aliases_json"])
        roles = json.loads(row["role_json"])
        known = {row["canonical_name"].lower(), *(value.lower() for value in aliases)}
        for candidate in (name, alias):
            if candidate and candidate.strip().lower() not in known:
                aliases.append(candidate.strip())
                known.add(candidate.strip().lower())
        if role and role not in roles:
            roles.append(role)
        self.connection.execute(
            "UPDATE entities SET aliases_json = ?, role_json = ? WHERE id = ?",
            (json.dumps(aliases), json.dumps(roles), entity_id),
        )

    def insert_fact(
        self,
        subject_entity_id: int,
        predicate: str,
        attr_key: str | None,
        object_text: str,
        object_entity_id: int | None,
        quote: str,
        source_turn_id: int,
        session_id: int,
        domains: Iterable[str],
        tier: Tier,
    ) -> int:
        with self.lock:
            cursor = self.connection.execute(
                """INSERT INTO facts (subject_entity_id, predicate, attr_key, object_text, object_entity_id, quote,
                   source_turn_id, session_idx, valid_from, recorded_at, domain_json, tier)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    subject_entity_id, predicate, attr_key, object_text, object_entity_id, quote, source_turn_id,
                    session_id, session_id, utc_now(), json.dumps(sorted(set(domains))), tier.value,
                ),
            )
            return int(cursor.lastrowid)

    def close_fact(self, fact_id: int, closing_session_id: int) -> None:
        with self.lock:
            self.connection.execute("UPDATE facts SET valid_to = ? WHERE id = ?", (closing_session_id, fact_id))

    def live_facts_for_subject(self, subject_entity_id: int, predicate: str | None = None) -> list[sqlite3.Row]:
        sql = f"SELECT f.* FROM facts f WHERE {LIVE_FACT_FILTER} AND f.subject_entity_id = ?"
        params: list[object] = [subject_entity_id]
        if predicate:
            sql += " AND f.predicate = ?"
            params.append(predicate)
        return list(self.connection.execute(sql, params))

    def live_facts(self) -> list[sqlite3.Row]:
        return list(self.connection.execute(f"SELECT f.* FROM facts f WHERE {LIVE_FACT_FILTER} ORDER BY f.id"))

    def facts_touching_entities(self, entity_ids: Iterable[int], live_only: bool = True) -> list[sqlite3.Row]:
        ids = list(entity_ids)
        if not ids:
            return []
        marks = ",".join("?" for _ in ids)
        liveness = f"AND {LIVE_FACT_FILTER}" if live_only else "AND f.erased_at IS NULL"
        sql = f"""SELECT f.* FROM facts f WHERE (f.subject_entity_id IN ({marks}) OR f.object_entity_id IN ({marks}))
                  {liveness} ORDER BY f.id"""
        return list(self.connection.execute(sql, ids + ids))

    def superseded_versions(self, subject_entity_id: int, predicate: str, attr_key: str | None) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                """SELECT * FROM facts WHERE subject_entity_id = ? AND predicate = ? AND IFNULL(attr_key, '') = IFNULL(?, '')
                   AND valid_to IS NOT NULL AND erased_at IS NULL ORDER BY id""",
                (subject_entity_id, predicate, attr_key),
            )
        )

    def facts_from_turn(self, turn_id: int) -> list[sqlite3.Row]:
        return list(self.connection.execute("SELECT * FROM facts WHERE source_turn_id = ? AND erased_at IS NULL", (turn_id,)))

    def facts_from_session(self, session_id: int) -> list[sqlite3.Row]:
        return list(self.connection.execute("SELECT * FROM facts WHERE session_idx = ? AND erased_at IS NULL", (session_id,)))

    def all_unerased_facts(self) -> list[sqlite3.Row]:
        return list(self.connection.execute("SELECT * FROM facts WHERE erased_at IS NULL ORDER BY id"))

    def set_fact_confidentiality(self, fact_id: int, is_confidential: bool, share_with: list[str]) -> None:
        with self.lock:
            self.connection.execute(
                "UPDATE facts SET confidential = ?, share_with_json = ? WHERE id = ?",
                (int(is_confidential), json.dumps(share_with), fact_id),
            )

    def previous_user_turn_id(self, turn_id: int) -> int | None:
        row = self.connection.execute(
            "SELECT id FROM turns WHERE role = 'user' AND id < ? ORDER BY id DESC LIMIT 1", (turn_id,)
        ).fetchone()
        return int(row["id"]) if row else None

    def tombstone_fact(self, fact_id: int) -> None:
        with self.lock:
            self.connection.execute(
                "UPDATE facts SET object_text = ?, quote = ?, attr_key = NULL, erased_at = ? WHERE id = ?",
                (REDACTED_MARKER, REDACTED_MARKER, utc_now(), fact_id),
            )
            self.delete_fact_vectors([fact_id])

    def redact_fact_text(self, fact_id: int, object_text: str, quote: str) -> None:
        with self.lock:
            self.connection.execute("UPDATE facts SET object_text = ?, quote = ? WHERE id = ?", (object_text, quote, fact_id))
            self.delete_fact_vectors([fact_id])

    def tombstone_entity(self, entity_id: int) -> None:
        with self.lock:
            self.connection.execute(
                "UPDATE entities SET canonical_name = ?, aliases_json = '[]', role_json = '[]', erased_at = ? WHERE id = ?",
                (REDACTED_MARKER, utc_now(), entity_id),
            )
            touching = self.connection.execute(
                "SELECT id FROM facts WHERE subject_entity_id = ? OR object_entity_id = ?", (entity_id, entity_id)
            ).fetchall()
            self.delete_fact_vectors([int(row["id"]) for row in touching])

    def replace_state(self, plans: Iterable[tuple[int, str, str | None, str, str, int | None]], todos: Iterable[tuple[int, str, str, int | None]]) -> None:
        with self.lock:
            self.connection.execute("DELETE FROM plans")
            self.connection.execute("DELETE FROM todos")
            self.connection.executemany(
                "INSERT INTO plans (fact_id, title, starts_at, people_json, status, status_fact_id) VALUES (?, ?, ?, ?, ?, ?)", list(plans)
            )
            self.connection.executemany("INSERT INTO todos (fact_id, text, status, done_by_fact_id) VALUES (?, ?, ?, ?)", list(todos))

    def plans(self) -> list[sqlite3.Row]:
        return list(self.connection.execute("SELECT * FROM plans ORDER BY starts_at IS NULL, starts_at, fact_id"))

    def plan_for_fact(self, fact_id: int) -> sqlite3.Row | None:
        return self.connection.execute("SELECT * FROM plans WHERE fact_id = ?", (fact_id,)).fetchone()

    def todos(self) -> list[sqlite3.Row]:
        return list(self.connection.execute("SELECT * FROM todos ORDER BY id"))

    def todos_for_fact(self, fact_id: int) -> list[sqlite3.Row]:
        return list(self.connection.execute("SELECT * FROM todos WHERE fact_id = ? ORDER BY id", (fact_id,)))

    def fact_vectors(self, fact_ids: Iterable[int]) -> dict[int, tuple[str, bytes]]:
        ids = list(fact_ids)
        if not ids:
            return {}
        placeholders = ",".join("?" * len(ids))
        rows = self.connection.execute(f"SELECT * FROM fact_vectors WHERE fact_id IN ({placeholders})", ids)
        return {int(row["fact_id"]): (row["text_digest"], bytes(row["vector"])) for row in rows}

    def put_fact_vectors(self, entries: Iterable[tuple[int, str, bytes]]) -> None:
        with self.lock:
            self.connection.executemany(
                "INSERT OR REPLACE INTO fact_vectors (fact_id, text_digest, vector) VALUES (?, ?, ?)", list(entries)
            )

    def delete_fact_vectors(self, fact_ids: Iterable[int]) -> None:
        with self.lock:
            self.connection.executemany("DELETE FROM fact_vectors WHERE fact_id = ?", [(fact_id,) for fact_id in fact_ids])

    def delete_vectors_of_dead_facts(self) -> None:
        with self.lock:
            self.connection.execute(
                "DELETE FROM fact_vectors WHERE fact_id NOT IN (SELECT id FROM facts WHERE erased_at IS NULL)"
            )

    def all_turns(self) -> list[sqlite3.Row]:
        return list(self.connection.execute("SELECT * FROM turns ORDER BY id"))

    def update_turn_text(self, turn_id: int, text: str) -> None:
        with self.lock:
            self.connection.execute("UPDATE turns SET text = ?, redacted_at = ? WHERE id = ?", (text, utc_now(), turn_id))

    def close(self) -> None:
        with self.lock:
            self.connection.close()

    def vacuum(self) -> None:
        with self.lock:
            self.connection.execute("VACUUM")

    def scrub_salt(self) -> str:
        with self.lock:
            row = self.connection.execute("SELECT salt FROM scrub_salt WHERE id = 1").fetchone()
            if row is not None:
                return row["salt"]
            salt = secrets.token_hex(SCRUB_SALT_BYTES)
            self.connection.execute("INSERT INTO scrub_salt (id, salt) VALUES (1, ?)", (salt,))
            return salt

    def add_scrub_digests(self, digests: Iterable[tuple[str, int]]) -> None:
        with self.lock:
            self.connection.executemany("INSERT OR IGNORE INTO scrub_digests (digest, word_count) VALUES (?, ?)", list(digests))

    def scrub_digests_by_length(self) -> dict[int, set[str]]:
        by_length: dict[int, set[str]] = {}
        for row in self.connection.execute("SELECT digest, word_count FROM scrub_digests"):
            by_length.setdefault(int(row["word_count"]), set()).add(row["digest"])
        return by_length

    def log_deletion(self, target: dict[str, object], request_turn_id: int, report: dict[str, object]) -> int:
        with self.lock:
            cursor = self.connection.execute(
                "INSERT INTO deletions (target_json, request_turn_id, requested_at, report_json) VALUES (?, ?, ?, ?)",
                (json.dumps(target), request_turn_id, utc_now(), json.dumps(report)),
            )
            return int(cursor.lastrowid)

    def forgotten_source_message_ids(self, topic_digests: set[str] | None = None) -> list[str]:
        message_ids: list[str] = []
        for deletion in self.connection.execute("SELECT target_json, request_turn_id FROM deletions ORDER BY id"):
            target = json.loads(deletion["target_json"])
            if topic_digests is not None and not _covers_topic(set(target.get("topic_digests", [])), topic_digests):
                continue
            fact_ids = [int(fact_id) for fact_id in target.get("fact_ids", [])]
            sessions = [int(row["session_idx"]) for fact_id in fact_ids for row in self.connection.execute("SELECT session_idx FROM facts WHERE id = ?", (fact_id,))]
            request_turn = self.get_turn(int(deletion["request_turn_id"]))
            if request_turn is not None:
                sessions.append(int(request_turn["session_idx"]))
            message_ids.extend(self.message_id_for_session(session) for session in sessions)
        return list(dict.fromkeys(message_ids))

    def log_llm_call(
        self,
        purpose: LlmPurpose,
        model: str,
        input_tokens: int,
        output_tokens: int,
        session_id: int | None,
        cache_read_tokens: int | None = None,
        cache_write_tokens: int | None = None,
        cost_usd: float | None = None,
    ) -> None:
        with self.lock:
            self.connection.execute(
                """INSERT INTO llm_calls (purpose, model, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens,
                   cost_usd, session_idx, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (purpose.value, model, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, cost_usd, session_id, utc_now()),
            )


def _covers_topic(topic: set[str], question: set[str]) -> bool:
    return bool(topic) and len(topic & question) >= min(MIN_TOPIC_OVERLAP, len(topic))


def _contains_word(haystack: str, needle: str) -> bool:
    start = haystack.find(needle)
    while start != -1:
        before_ok = start == 0 or not haystack[start - 1].isalnum()
        end = start + len(needle)
        after_ok = end == len(haystack) or not haystack[end].isalnum()
        if before_ok and after_ok:
            return True
        start = haystack.find(needle, start + 1)
    return False
