"""Verifier-PASS findings wait here until the owner approves them into memory.

A model PASS is a proposal. All orchestrator/loop/CLI paths queue findings here.
approve() requires complete original artifacts and a payload-scoped human review;
the memory insertion and its acceptance record commit together. Rejected and
historical findings stay as history, without retrospective verification.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .capabilities import CapabilitySet
from .acceptance import PromotionApproval, accept
from .models import Capability, MemoryRecord, ProvisionalFinding
from .storage.memory import MemoryStore

APPROVAL_CAPABILITIES = CapabilitySet(frozenset({Capability.WRITE_MEMORY}))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _accepted_in_memory(memory_path: Path, memory_id: str) -> bool:
    if not memory_path.is_file():
        return False
    connection = sqlite3.connect(f"{memory_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        if not connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'memory_acceptance'").fetchone():
            return False
        return connection.execute("SELECT 1 FROM memory_acceptance WHERE memory_id = ?",
                                  (memory_id,)).fetchone() is not None
    finally:
        connection.close()


class PendingQueue:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.connection = sqlite3.connect(path, timeout=10)   # loop thread writes while the UI reads
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode = WAL")
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS pending (
                memory_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                claim_id TEXT NOT NULL,
                statement TEXT NOT NULL,
                why TEXT NOT NULL,
                finding_json TEXT NOT NULL,
                record_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'PENDING'
                    CHECK (status IN ('PENDING', 'APPROVED', 'REJECTED')),
                queued_at TEXT NOT NULL,
                decided_at TEXT,
                decided_by TEXT
            )""")
        columns = {row[1] for row in self.connection.execute("PRAGMA table_info(pending)")}
        for column in ("researcher_model", "verifier_model"):   # added after the first release
            if column not in columns:
                self.connection.execute(f"ALTER TABLE pending ADD COLUMN {column} TEXT NOT NULL DEFAULT ''")
        self.connection.commit()

    def add(self, finding: ProvisionalFinding, record: MemoryRecord, *,
            researcher_model: str = "", verifier_model: str = "") -> str:
        if not finding.eligible_for_memory:
            raise ValueError("only verifier-passed findings can wait for approval")
        if record.source_claim_id != finding.claim.claim_id:
            raise ValueError("record must reference the passed claim")
        self.connection.execute(
            "INSERT INTO pending (memory_id, run_id, claim_id, statement, why, finding_json, record_json,"
            " queued_at, researcher_model, verifier_model) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (record.id, record.source_run_id, record.source_claim_id, record.statement, record.why,
             finding.model_dump_json(), record.model_dump_json(), _now(), researcher_model, verifier_model))
        self.connection.commit()
        return record.id

    def pending(self, limit: int = 200, *, run_id: str | None = None) -> list[sqlite3.Row]:
        return self.connection.execute(
            "SELECT memory_id, run_id, statement, why, queued_at, researcher_model, verifier_model FROM pending"
            " WHERE status = 'PENDING' AND (? IS NULL OR run_id = ?) ORDER BY queued_at LIMIT ?",
            (run_id, run_id, limit)).fetchall()

    def scorecard(self) -> list[sqlite3.Row]:
        """The owner's decisions per verifier model: how often a verifier PASS was accepted."""
        return self.connection.execute(
            "SELECT verifier_model, SUM(status = 'APPROVED') AS approved, SUM(status = 'REJECTED') AS rejected"
            " FROM pending WHERE status != 'PENDING' GROUP BY verifier_model ORDER BY verifier_model").fetchall()

    def decisions(self) -> list[sqlite3.Row]:
        return self.connection.execute(
            "SELECT run_id, status FROM pending WHERE status IN ('APPROVED', 'REJECTED')").fetchall()

    def decided_since(self, since: str) -> tuple[int, int, int]:
        """(approved, rejected) decided at or after the UTC ISO time `since`, and all decisions ever."""
        approved, rejected = self.connection.execute(
            "SELECT COALESCE(SUM(status = 'APPROVED'), 0), COALESCE(SUM(status = 'REJECTED'), 0) FROM pending"
            " WHERE status != 'PENDING' AND decided_at >= ?", (since,)).fetchone()
        total = self.connection.execute("SELECT COUNT(*) FROM pending WHERE status != 'PENDING'").fetchone()[0]
        return approved, rejected, total

    def count(self) -> int:
        return self.connection.execute("SELECT COUNT(*) FROM pending WHERE status = 'PENDING'").fetchone()[0]

    def review(self, memory_id: str, memory_path: Path, runs_path: Path, *,
               reviewer: str, criterion: str, identity_evidence: str,
               contradiction_resolution: str = "") -> PromotionApproval:
        row = self._pending_row(memory_id)
        finding = ProvisionalFinding.model_validate_json(row["finding_json"])
        record = MemoryRecord.model_validate_json(row["record_json"])
        run_path = (runs_path / record.source_run_id).resolve()
        if not run_path.is_relative_to(runs_path.resolve()):
            raise ValueError("run must stay inside the configured run directory")
        return accept(finding, record, run_path, memory_path, reviewer=reviewer,
                      criterion=criterion, identity_evidence=identity_evidence,
                      contradiction_resolution=contradiction_resolution)

    def approve(self, memory_id: str, memory_path: Path, *, decided_by: str = "owner",
                approval: PromotionApproval | None = None) -> None:
        row = self._pending_row(memory_id)
        finding = ProvisionalFinding.model_validate_json(row["finding_json"])
        record = MemoryRecord.model_validate_json(row["record_json"])
        memory = MemoryStore(memory_path, APPROVAL_CAPABILITIES)
        try:
            memory.promote(finding, record, approval=approval)
        finally:
            memory.close()
        self._decide(memory_id, "APPROVED", approval.document["reviewer"])

    def reject(self, memory_id: str, *, decided_by: str = "owner", memory_path: Path | None = None) -> None:
        self._pending_row(memory_id)
        if memory_path is not None and _accepted_in_memory(memory_path, memory_id):
            # An approval whose queue update was cut off (app closed): rejecting here would leave
            # a REJECTED finding live in memory and in recall.
            raise ValueError(f"{memory_id} is already saved in memory (an earlier approval was cut off); "
                             "approve it to finish, then withdraw it if it is wrong")
        self._decide(memory_id, "REJECTED", decided_by)

    def _pending_row(self, memory_id: str) -> sqlite3.Row:
        row = self.connection.execute("SELECT * FROM pending WHERE memory_id = ?", (memory_id,)).fetchone()
        if row is None or row["status"] != "PENDING":
            raise ValueError(f"no pending finding {memory_id}")
        return row

    def _decide(self, memory_id: str, status: str, decided_by: str) -> None:
        self.connection.execute(
            "UPDATE pending SET status = ?, decided_at = ?, decided_by = ? WHERE memory_id = ? AND status = 'PENDING'",
            (status, _now(), decided_by, memory_id))
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()
