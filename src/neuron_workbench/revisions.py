"""Human evidence decisions, append-only; raw findings and confidence stay unchanged."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .acceptance import digest

STATES = ("ACTIVE", "QUALIFIED", "WITHDRAWN")


def has_revisions(connection):
    return connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='finding_revisions'").fetchone() is not None


def active_clause(connection, alias="m") -> str:
    if not has_revisions(connection):
        return "1=1"
    if alias not in {"m", "memory"}:
        raise ValueError("unsupported trusted SQL alias")
    return (f"NOT EXISTS (SELECT 1 FROM finding_revisions r WHERE r.memory_id={alias}.id "
            "AND r.seq=(SELECT MAX(r2.seq) FROM finding_revisions r2 WHERE r2.memory_id=r.memory_id) "
            "AND r.state='WITHDRAWN')")


def current(connection, memory_id):
    if not has_revisions(connection):
        return {"seq": 0, "state": "ACTIVE", "qualification": ""}
    row = connection.execute("SELECT seq, state, qualification FROM finding_revisions "
                             "WHERE memory_id=? ORDER BY seq DESC LIMIT 1", (memory_id,)).fetchone()
    return dict(zip(("seq", "state", "qualification"), row)) if row else {"seq": 0, "state": "ACTIVE", "qualification": ""}


def display_statement(connection, memory_id, statement):
    state = current(connection, memory_id)
    return statement + (" [Owner qualification: " + state["qualification"] + "]" if state["qualification"] else "")


class RevisionStore:
    def __init__(self, path: Path):
        if not path.is_file():
            raise FileNotFoundError("memory database is required")
        self.connection = sqlite3.connect(path, timeout=10)
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS finding_revisions (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id TEXT NOT NULL,
                state TEXT NOT NULL CHECK(state IN ('ACTIVE','QUALIFIED','WITHDRAWN')),
                qualification TEXT NOT NULL,
                reason TEXT NOT NULL,
                reviewer TEXT NOT NULL,
                evidence_json TEXT NOT NULL,
                original_hash TEXT NOT NULL,
                decided_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS revisions_memory ON finding_revisions(memory_id,seq);
        """)

    def decide(self, memory_id: str, state: str, *, reason: str, reviewer: str,
               evidence_ids: list[str], qualification: str = "", expected_seq: int) -> int:
        if state not in STATES or not reason.strip() or not reviewer.strip() or not evidence_ids:
            raise ValueError("state, human reviewer, reason and saved evidence IDs are required")
        if (state == "QUALIFIED") != bool(qualification.strip()):
            raise ValueError("a qualification is required only for QUALIFIED")
        with self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            original = self.connection.execute("SELECT * FROM memory WHERE id=?", (memory_id,)).fetchone()
            if original is None:
                raise ValueError("unknown finding")
            previous = current(self.connection, memory_id)
            if previous["seq"] != expected_seq:
                raise ValueError("finding changed while being reviewed; reload its history")
            if previous["state"] == state and previous["qualification"] == qualification.strip():
                raise ValueError("decision adds no state change")
            evidence = []
            for key in dict.fromkeys(evidence_ids):
                row = self.connection.execute("SELECT * FROM memory WHERE id=?", (key,)).fetchone()
                if row is None:
                    raise ValueError("evidence must reference an existing saved finding")
                if key != memory_id and current(self.connection, key)["state"] == "WITHDRAWN":
                    raise ValueError("withdrawn finding cannot support a new decision")
                evidence.append({"memory_id": key, "row": dict(row), "hash": digest(dict(row)),
                                 "revision": current(self.connection, key)})
            result = self.connection.execute("INSERT INTO finding_revisions "
                "(memory_id,state,qualification,reason,reviewer,evidence_json,original_hash,decided_at) "
                "VALUES (?,?,?,?,?,?,?,?)", (memory_id, state, qualification.strip(), reason.strip(),
                    reviewer.strip(), json.dumps(evidence, ensure_ascii=False, sort_keys=True), digest(dict(original)),
                    datetime.now(timezone.utc).isoformat()))
            return result.lastrowid

    def history(self, memory_id):
        return [dict(row) for row in self.connection.execute(
            "SELECT * FROM finding_revisions WHERE memory_id=? ORDER BY seq", (memory_id,))]

    def close(self):
        self.connection.close()
