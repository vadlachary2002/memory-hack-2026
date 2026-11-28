from __future__ import annotations

import json
import re
import sqlite3
from typing import Protocol

from .constants import USER_ENTITY_ID

HANDLE = re.compile(r"^@([A-Za-z0-9]+)[._-]([A-Za-z0-9]+)$")
SHORT_FORM = re.compile(r"^(?:@[A-Za-z0-9]+[._-][A-Za-z0-9]+|[A-Za-z]+ [A-Za-z]\.?)$")
NameKey = tuple[str, str]


class EntityRows(Protocol):
    def all_entities(self) -> list[sqlite3.Row]: ...


def name_forms(*labels: str | None) -> list[tuple[NameKey, bool]]:
    forms: list[tuple[NameKey, bool]] = []
    for label in labels:
        text = (label or "").strip()
        handle = HANDLE.match(text)
        if handle:
            forms.append(((handle.group(1).lower(), handle.group(2)[0].lower()), True))
            continue
        words = text.split()
        if len(words) >= 2 and not text.startswith("@"):
            last = words[-1].rstrip(".")
            forms.append(((words[0].lower(), last[0].lower()), len(last) == 1))
    return forms


def is_full_name(label: str) -> bool:
    forms = name_forms(label)
    return bool(forms) and not forms[0][1]


def is_short_form(label: str) -> bool:
    return bool(SHORT_FORM.match(label.strip()))


def short_form_map(store: EntityRows) -> dict[str, str]:
    owners: dict[str, set[int]] = {}
    full_name_of: dict[str, str] = {}
    for row in store.all_entities():
        canonical = row["canonical_name"]
        if row["id"] == USER_ENTITY_ID or row["erased_at"] or not is_full_name(canonical):
            continue
        for alias in json.loads(row["aliases_json"]):
            if is_short_form(alias):
                owners.setdefault(alias.lower(), set()).add(int(row["id"]))
                full_name_of[alias.lower()] = canonical
    return {alias: full_name_of[alias] for alias, ids in owners.items() if len(ids) == 1}


def expand_short_names(store: EntityRows, text: str) -> str:
    mapping = short_form_map(store)
    for alias in sorted(mapping, key=len, reverse=True):
        text = re.sub(rf"(?<![\w@]){re.escape(alias)}(?!\w)", mapping[alias], text, flags=re.IGNORECASE)
    return text
