from __future__ import annotations

import sqlite3

TABLE_NAMES = ("plans", "todos", "fact_vectors", "scrub_salt", "scrub_digests", "llm_calls", "deletions", "facts", "entities", "turns", "sessions")

DDL = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_idx INTEGER NOT NULL REFERENCES sessions(id),
    idx INTEGER NOT NULL,
    role TEXT NOT NULL,
    text TEXT NOT NULL,
    redacted_at TEXT,
    UNIQUE (session_idx, idx)
);

CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_name TEXT NOT NULL,
    type TEXT NOT NULL,
    aliases_json TEXT NOT NULL DEFAULT '[]',
    role_json TEXT NOT NULL DEFAULT '[]',
    erased_at TEXT
);

CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_entity_id INTEGER NOT NULL REFERENCES entities(id),
    predicate TEXT NOT NULL,
    attr_key TEXT,
    object_text TEXT NOT NULL,
    object_entity_id INTEGER REFERENCES entities(id),
    quote TEXT NOT NULL,
    source_turn_id INTEGER NOT NULL REFERENCES turns(id),
    session_idx INTEGER NOT NULL REFERENCES sessions(id),
    valid_from INTEGER NOT NULL REFERENCES sessions(id),
    valid_to INTEGER REFERENCES sessions(id),
    recorded_at TEXT NOT NULL,
    domain_json TEXT NOT NULL,
    tier TEXT NOT NULL,
    confidential INTEGER NOT NULL DEFAULT 0,
    share_with_json TEXT NOT NULL DEFAULT '[]',
    erased_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_facts_subject ON facts(subject_entity_id, predicate);
CREATE INDEX IF NOT EXISTS idx_facts_object ON facts(object_entity_id);
CREATE INDEX IF NOT EXISTS idx_facts_live ON facts(valid_to, erased_at);

CREATE TABLE IF NOT EXISTS deletions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    target_json TEXT NOT NULL,
    request_turn_id INTEGER NOT NULL REFERENCES turns(id),
    requested_at TEXT NOT NULL,
    report_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scrub_salt (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    salt TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scrub_digests (
    digest TEXT PRIMARY KEY,
    word_count INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS plans (
    fact_id INTEGER PRIMARY KEY REFERENCES facts(id),
    title TEXT NOT NULL,
    starts_at TEXT,
    people_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL,
    status_fact_id INTEGER REFERENCES facts(id)
);

CREATE TABLE IF NOT EXISTS todos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_id INTEGER NOT NULL REFERENCES facts(id),
    text TEXT NOT NULL,
    status TEXT NOT NULL,
    done_by_fact_id INTEGER REFERENCES facts(id)
);

CREATE TABLE IF NOT EXISTS fact_vectors (
    fact_id INTEGER PRIMARY KEY REFERENCES facts(id),
    text_digest TEXT NOT NULL,
    vector BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    purpose TEXT NOT NULL,
    model TEXT NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER,
    cache_write_tokens INTEGER,
    cost_usd REAL,
    session_idx INTEGER,
    created_at TEXT NOT NULL
);
"""


FACT_COLUMN_MIGRATIONS = (
    ("confidential", "INTEGER NOT NULL DEFAULT 0"),
    ("share_with_json", "TEXT NOT NULL DEFAULT '[]'"),
)


def add_missing_fact_columns(connection: sqlite3.Connection) -> None:
    existing = {row["name"] for row in connection.execute("PRAGMA table_info(facts)")}
    for name, definition in FACT_COLUMN_MIGRATIONS:
        if name not in existing:
            connection.execute(f"ALTER TABLE facts ADD COLUMN {name} {definition}")


def connect(path: str) -> sqlite3.Connection:
    connection = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA secure_delete=ON")
    connection.execute("PRAGMA journal_mode=DELETE")
    connection.execute("PRAGMA synchronous=OFF")
    return connection


def recreate_tables(connection: sqlite3.Connection) -> None:
    for table_name in TABLE_NAMES:
        connection.execute(f"DROP TABLE IF EXISTS {table_name}")
    connection.executescript(DDL)
