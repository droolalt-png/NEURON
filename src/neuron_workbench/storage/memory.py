from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from ..capabilities import CapabilitySet
from ..acceptance import PromotionApproval
from ..revisions import active_clause
from ..models import (
    AuditStatus, Capability, DataOrigin, KnowledgeRecord, KnowledgeRelationship,
    MeasurementObservation, MeasurementTimeWindow, MeasurementTransformation,
    MemoryRecord, MetricDefinition, MetricScaleType, ObservationComparison,
    ProvisionalFinding, ResidualRecord, Source, StructuredSource, StructuredEvidence, TransformationKind,
    TransformationOperation,
    canonical_metadata_text, ratio, relative_change_percent,
)


class MemoryStore:
    def __init__(self, path: Path, capabilities: CapabilitySet, *, initialize: bool = True):
        capabilities.require(Capability.WRITE_MEMORY)
        if initialize:
            path.parent.mkdir(parents=True, exist_ok=True)
        elif not path.is_file():
            raise FileNotFoundError(f"memory database does not exist: {path}")
        self.connection = sqlite3.connect(path, timeout=10)   # the UI reads while approvals write
        self.path = path.resolve()
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.execute("PRAGMA journal_mode = WAL")
        if initialize:
            try:
                self._initialize()
            except Exception:
                self.connection.close()
                raise

    def _initialize(self) -> None:
        self._validate_structured_schema()
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS memory (
                id TEXT PRIMARY KEY,
                type TEXT NOT NULL,
                statement TEXT NOT NULL,
                why TEXT NOT NULL,
                project TEXT NOT NULL,
                source_run_id TEXT NOT NULL,
                source_claim_id TEXT,
                provenance_json TEXT NOT NULL,
                confidence REAL NOT NULL,
                importance REAL NOT NULL,
                created_at TEXT NOT NULL,
                last_used_at TEXT,
                decay_policy TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
                id UNINDEXED, statement, why, content='memory', content_rowid='rowid'
            );
            CREATE TABLE IF NOT EXISTS memory_acceptance (
                memory_id TEXT PRIMARY KEY REFERENCES memory(id),
                payload_hash TEXT NOT NULL,
                approval_json TEXT NOT NULL
            );
            CREATE TRIGGER IF NOT EXISTS memory_ai AFTER INSERT ON memory BEGIN
                INSERT INTO memory_fts(rowid, id, statement, why)
                VALUES (new.rowid, new.id, new.statement, new.why);
            END;
            CREATE TABLE IF NOT EXISTS knowledge_records (
                stable_id TEXT PRIMARY KEY,
                record_type TEXT NOT NULL,
                epistemic_status TEXT NOT NULL,
                verification_state TEXT NOT NULL,
                statement TEXT NOT NULL,
                provenance_json TEXT NOT NULL,
                source_refs_json TEXT NOT NULL,
                evidence_refs_json TEXT NOT NULL,
                producing_run_id TEXT,
                verification_ref TEXT,
                verification_reason TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS knowledge_relationships (
                stable_id TEXT PRIMARY KEY,
                source_record_id TEXT NOT NULL,
                target_record_id TEXT NOT NULL,
                relationship_type TEXT NOT NULL,
                provenance_json TEXT NOT NULL,
                producing_run_id TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (source_record_id) REFERENCES knowledge_records(stable_id),
                FOREIGN KEY (target_record_id) REFERENCES knowledge_records(stable_id)
            );
            CREATE INDEX IF NOT EXISTS knowledge_relationships_source
            ON knowledge_relationships(source_record_id);
            CREATE INDEX IF NOT EXISTS knowledge_relationships_target
            ON knowledge_relationships(target_record_id);
            CREATE TABLE IF NOT EXISTS knowledge_residuals (
                stable_id TEXT PRIMARY KEY,
                residual_type TEXT NOT NULL,
                statement TEXT NOT NULL,
                source_refs_json TEXT NOT NULL,
                evidence_refs_json TEXT NOT NULL,
                producing_run_id TEXT,
                verification_ref TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS knowledge_residual_records (
                residual_id TEXT NOT NULL,
                record_id TEXT NOT NULL,
                PRIMARY KEY (residual_id, record_id),
                FOREIGN KEY (residual_id) REFERENCES knowledge_residuals(stable_id),
                FOREIGN KEY (record_id) REFERENCES knowledge_records(stable_id)
            );
            CREATE INDEX IF NOT EXISTS knowledge_residual_records_record
            ON knowledge_residual_records(record_id);
            CREATE TABLE IF NOT EXISTS metric_definitions (
                stable_id TEXT PRIMARY KEY,
                metric_name TEXT NOT NULL,
                display_units TEXT NOT NULL,
                canonical_units TEXT NOT NULL,
                scale_type TEXT NOT NULL,
                denominator_meaning TEXT NOT NULL,
                improvement_direction TEXT NOT NULL,
                limitations TEXT NOT NULL,
                provenance_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS measurement_observations (
                stable_id TEXT PRIMARY KEY,
                metric_definition_id TEXT NOT NULL,
                knowledge_record_id TEXT NOT NULL,
                value_text TEXT NOT NULL,
                value_basis TEXT NOT NULL,
                transformation_kind TEXT NOT NULL,
                data_origin TEXT NOT NULL,
                denominator_value_text TEXT,
                time_window_start TEXT,
                time_window_end TEXT,
                source_refs_json TEXT NOT NULL,
                evidence_refs_json TEXT NOT NULL,
                producing_run_id TEXT,
                method TEXT,
                assumptions_json TEXT NOT NULL,
                provenance_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (metric_definition_id) REFERENCES metric_definitions(stable_id),
                FOREIGN KEY (knowledge_record_id) REFERENCES knowledge_records(stable_id)
            );
            CREATE INDEX IF NOT EXISTS measurement_observations_knowledge_record
            ON measurement_observations(knowledge_record_id);
            CREATE TABLE IF NOT EXISTS measurement_comparisons (
                stable_id TEXT PRIMARY KEY,
                baseline_observation_id TEXT NOT NULL,
                comparison_observation_id TEXT NOT NULL,
                provenance_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (baseline_observation_id) REFERENCES measurement_observations(stable_id),
                FOREIGN KEY (comparison_observation_id) REFERENCES measurement_observations(stable_id)
            );
            CREATE TABLE IF NOT EXISTS measurement_transformations (
                output_observation_id TEXT PRIMARY KEY,
                operation TEXT NOT NULL,
                formula TEXT NOT NULL,
                method TEXT NOT NULL,
                method_version TEXT NOT NULL,
                provenance_json TEXT NOT NULL,
                FOREIGN KEY (output_observation_id) REFERENCES measurement_observations(stable_id)
            );
            CREATE TABLE IF NOT EXISTS measurement_transformation_inputs (
                output_observation_id TEXT NOT NULL,
                input_observation_id TEXT NOT NULL,
                input_role TEXT NOT NULL,
                input_order INTEGER NOT NULL,
                PRIMARY KEY (output_observation_id, input_observation_id),
                UNIQUE (output_observation_id, input_role, input_order),
                FOREIGN KEY (output_observation_id) REFERENCES measurement_transformations(output_observation_id),
                FOREIGN KEY (input_observation_id) REFERENCES measurement_observations(stable_id)
            );
            CREATE TABLE IF NOT EXISTS structured_sources (
                source_id TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (source_id, content_hash)
            );
            CREATE TABLE IF NOT EXISTS structured_evidence (
                evidence_id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL,
                source_content_hash TEXT NOT NULL,
                table_id TEXT NOT NULL,
                row_index INTEGER NOT NULL,
                column_index INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                UNIQUE (source_id, source_content_hash, table_id, row_index, column_index),
                FOREIGN KEY (source_id, source_content_hash)
                    REFERENCES structured_sources(source_id, content_hash)
            );
            CREATE INDEX IF NOT EXISTS structured_evidence_source
            ON structured_evidence(source_id, source_content_hash, table_id, row_index, column_index);
            """
        )
        self.connection.commit()

    def _validate_structured_schema(self) -> None:
        """Reject incompatible drafts before initialization can change the database."""
        expected = {
            "structured_sources": [
                ("source_id", "TEXT", 1, 1), ("content_hash", "TEXT", 1, 2),
                ("payload_json", "TEXT", 1, 0),
            ],
            "structured_evidence": [
                ("evidence_id", "TEXT", 0, 1), ("source_id", "TEXT", 1, 0),
                ("source_content_hash", "TEXT", 1, 0), ("table_id", "TEXT", 1, 0),
                ("row_index", "INTEGER", 1, 0), ("column_index", "INTEGER", 1, 0),
                ("payload_json", "TEXT", 1, 0),
            ],
        }
        objects = dict(self.connection.execute(
            "SELECT name, type FROM sqlite_master WHERE name IN (?, ?)", tuple(expected)
        ))
        if not objects:
            return

        def reject() -> None:
            raise ValueError("unsupported draft structured-evidence schema; preserve the database before migration")

        if objects != {name: "table" for name in expected}:
            reject()
        for table, columns in expected.items():
            actual = [(r[1], r[2].upper(), r[3], r[5]) for r in
                      self.connection.execute(f"PRAGMA table_info({table})")]
            if actual != columns:
                reject()
        coordinate = ["source_id", "source_content_hash", "table_id", "row_index", "column_index"]
        unique_indexes = []
        for row in self.connection.execute("PRAGMA index_list(structured_evidence)"):
            if row[2] and not row[4]:
                index_name = row[1].replace('"', '""')
                unique_indexes.append([r[2] for r in self.connection.execute(
                    f'PRAGMA index_info("{index_name}")')])
        if coordinate not in unique_indexes:
            reject()
        foreign_keys = list(self.connection.execute("PRAGMA foreign_key_list(structured_evidence)"))
        if len(foreign_keys) != 2:
            reject()
        foreign_keys.sort(key=lambda row: row[1])
        if (foreign_keys[0][0] != foreign_keys[1][0] or
                [(r[1], r[2], r[3], r[4], r[5], r[6]) for r in foreign_keys] != [
                    (0, "structured_sources", "source_id", "source_id", "NO ACTION", "NO ACTION"),
                    (1, "structured_sources", "source_content_hash", "content_hash", "NO ACTION", "NO ACTION"),
                ]):
            reject()

    def promote(self, finding: ProvisionalFinding, record: MemoryRecord, *,
                approval: PromotionApproval | None = None) -> None:
        if finding.audit.status is not AuditStatus.PASS:
            raise ValueError("only verifier-passed findings may enter durable memory")
        if finding.claim.claim_id != finding.audit.claim_id:
            raise ValueError("claim/audit mismatch")
        if record.source_claim_id != finding.claim.claim_id:
            raise ValueError("memory must reference the passed claim")
        if not isinstance(approval, PromotionApproval):
            raise ValueError("payload-scoped human acceptance is required")
        approval.validate(finding, record, self.path)
        values = record.model_dump(mode="json")
        values["provenance"] = json.dumps(values.pop("provenance"), ensure_ascii=False)
        with self.connection:
            existing = self.connection.execute(
                "SELECT payload_hash FROM memory_acceptance WHERE memory_id = ?", (record.id,)).fetchone()
            if existing is not None:
                if existing[0] != approval.document["payload_hash"]:
                    raise ValueError("existing acceptance belongs to another payload")
                stored = self.connection.execute("SELECT * FROM memory WHERE id=?", (record.id,)).fetchone()
                if stored is None:
                    raise ValueError("accepted finding was set aside; use its explicit recovery workflow")
                expected = {**values, "provenance_json": values["provenance"]}
                del expected["provenance"]
                if dict(stored) != expected:
                    raise ValueError("accepted memory differs from its original payload")
                return  # recovery after the queue decision failed, never trust an unreceipted row
            self.connection.execute(
            """
            INSERT INTO memory (
                id, type, statement, why, project, source_run_id, source_claim_id,
                provenance_json, confidence, importance, created_at, last_used_at, decay_policy
            ) VALUES (
                :id, :type, :statement, :why, :project, :source_run_id, :source_claim_id,
                :provenance, :confidence, :importance, :created_at, :last_used_at, :decay_policy
            )
            """,
            values,
            )
            self.connection.execute("INSERT INTO memory_acceptance VALUES (?, ?, ?)",
                                    (record.id, approval.document["payload_hash"],
                                     json.dumps(approval.document, ensure_ascii=False, sort_keys=True)))

    def search(self, query: str, *, project: str | None = None, memory_type: str | None = None,
               limit: int = 10) -> list[dict]:
        clauses = ["memory_fts MATCH ?", active_clause(self.connection)]
        params: list[object] = [query]
        if project:
            clauses.append("m.project = ?")
            params.append(project)
        if memory_type:
            clauses.append("m.type = ?")
            params.append(memory_type)
        params.append(limit)
        rows = self.connection.execute(
            f"""
            SELECT m.* FROM memory_fts
            JOIN memory m ON m.rowid = memory_fts.rowid
            WHERE {' AND '.join(clauses)}
            ORDER BY m.importance DESC, m.created_at DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [dict(row) for row in rows]

    def add_knowledge_record(self, record: KnowledgeRecord) -> None:
        values = record.model_dump(mode="json")
        values["provenance_json"] = _json(values.pop("provenance"))
        values["source_refs_json"] = _json(values.pop("source_refs"))
        values["evidence_refs_json"] = _json(values.pop("evidence_refs"))
        self.connection.execute(
            """
            INSERT INTO knowledge_records (
                stable_id, record_type, epistemic_status, verification_state, statement,
                provenance_json, source_refs_json, evidence_refs_json, producing_run_id,
                verification_ref, verification_reason, created_at
            ) VALUES (
                :stable_id, :record_type, :epistemic_status, :verification_state, :statement,
                :provenance_json, :source_refs_json, :evidence_refs_json, :producing_run_id,
                :verification_ref, :verification_reason, :created_at
            )
            """,
            values,
        )
        self.connection.commit()

    def add_knowledge_relationship(self, relationship: KnowledgeRelationship) -> None:
        values = relationship.model_dump(mode="json")
        values["provenance_json"] = _json(values.pop("provenance"))
        self.connection.execute(
            """
            INSERT INTO knowledge_relationships (
                stable_id, source_record_id, target_record_id, relationship_type,
                provenance_json, producing_run_id, created_at
            ) VALUES (
                :stable_id, :source_record_id, :target_record_id, :relationship_type,
                :provenance_json, :producing_run_id, :created_at
            )
            """,
            values,
        )
        self.connection.commit()

    def add_residual(self, residual: ResidualRecord) -> None:
        values = residual.model_dump(mode="json")
        record_ids = values.pop("knowledge_record_ids")
        values["source_refs_json"] = _json(values.pop("source_refs"))
        values["evidence_refs_json"] = _json(values.pop("evidence_refs"))
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO knowledge_residuals (
                    stable_id, residual_type, statement, source_refs_json,
                    evidence_refs_json, producing_run_id, verification_ref, created_at
                ) VALUES (
                    :stable_id, :residual_type, :statement, :source_refs_json,
                    :evidence_refs_json, :producing_run_id, :verification_ref, :created_at
                )
                """,
                values,
            )
            self.connection.executemany(
                "INSERT INTO knowledge_residual_records (residual_id, record_id) VALUES (?, ?)",
                [(residual.stable_id, record_id) for record_id in record_ids],
            )

    def get_knowledge_record(self, stable_id: str) -> KnowledgeRecord | None:
        row = self.connection.execute(
            "SELECT * FROM knowledge_records WHERE stable_id = ?", (stable_id,)
        ).fetchone()
        return _knowledge_record(row) if row else None

    def relationships_for(self, stable_id: str, *, direction: str = "both") -> list[KnowledgeRelationship]:
        if direction == "outgoing":
            clause, params = "source_record_id = ?", (stable_id,)
        elif direction == "incoming":
            clause, params = "target_record_id = ?", (stable_id,)
        elif direction == "both":
            clause, params = "source_record_id = ? OR target_record_id = ?", (stable_id, stable_id)
        else:
            raise ValueError("direction must be outgoing, incoming, or both")
        rows = self.connection.execute(
            f"SELECT * FROM knowledge_relationships WHERE {clause} ORDER BY created_at, stable_id",
            params,
        ).fetchall()
        return [_knowledge_relationship(row) for row in rows]

    def dependencies_for(self, stable_id: str) -> list[KnowledgeRelationship]:
        return self._dependency_traversal(stable_id, reverse=False)

    def dependents_for(self, stable_id: str) -> list[KnowledgeRelationship]:
        return self._dependency_traversal(stable_id, reverse=True)

    def _dependency_traversal(self, stable_id: str, *, reverse: bool) -> list[KnowledgeRelationship]:
        if reverse:
            join = "r.target_record_id = reachable.record_id"
            next_record = "r.source_record_id"
        else:
            join = "r.source_record_id = reachable.record_id"
            next_record = "r.target_record_id"
        rows = self.connection.execute(
            f"""
            WITH RECURSIVE reachable(record_id) AS (
                VALUES (?)
                UNION
                SELECT {next_record}
                FROM knowledge_relationships r
                JOIN reachable ON {join}
                WHERE r.relationship_type = 'DEPENDS_ON'
            )
            SELECT DISTINCT r.*
            FROM knowledge_relationships r
            JOIN reachable ON {join}
            WHERE r.relationship_type = 'DEPENDS_ON'
            ORDER BY r.created_at, r.stable_id
            """,
            (stable_id,),
        ).fetchall()
        return [_knowledge_relationship(row) for row in rows]

    def contradictions_for(self, stable_id: str) -> list[KnowledgeRelationship]:
        rows = self.connection.execute(
            """
            SELECT * FROM knowledge_relationships
            WHERE relationship_type = 'CONTRADICTS'
              AND (source_record_id = ? OR target_record_id = ?)
            ORDER BY created_at, stable_id
            """,
            (stable_id, stable_id),
        ).fetchall()
        return [_knowledge_relationship(row) for row in rows]

    def residuals_for(self, stable_id: str) -> list[ResidualRecord]:
        rows = self.connection.execute(
            """
            SELECT r.* FROM knowledge_residual_records rr
            JOIN knowledge_residuals r ON r.stable_id = rr.residual_id
            WHERE rr.record_id = ? ORDER BY r.created_at, r.stable_id
            """,
            (stable_id,),
        ).fetchall()
        return [_residual(row, self._residual_record_ids(row["stable_id"])) for row in rows]

    def _residual_record_ids(self, residual_id: str) -> list[str]:
        rows = self.connection.execute(
            "SELECT record_id FROM knowledge_residual_records WHERE residual_id = ? "
            "ORDER BY record_id",
            (residual_id,),
        ).fetchall()
        return [row["record_id"] for row in rows]

    def search_knowledge(self, query: str, *, record_type: str | None = None,
                         verification_state: str | None = None,
                         limit: int = 10) -> list[KnowledgeRecord]:
        if not query.strip():
            raise ValueError("knowledge search query must not be empty")
        if limit < 1:
            raise ValueError("knowledge search limit must be positive")
        clauses = ["statement LIKE ? ESCAPE '\\'"]
        params: list[object] = [f"%{_escape_like(query)}%"]
        if record_type:
            clauses.append("record_type = ?")
            params.append(record_type)
        if verification_state:
            clauses.append("verification_state = ?")
            params.append(verification_state)
        params.append(limit)
        rows = self.connection.execute(
            f"SELECT * FROM knowledge_records WHERE {' AND '.join(clauses)} "
            "ORDER BY created_at DESC, stable_id LIMIT ?",
            params,
        ).fetchall()
        return [_knowledge_record(row) for row in rows]

    def add_structured_source(self, source: Source) -> None:
        source = StructuredSource.model_validate(source.model_dump())
        with self.connection:
            self.connection.execute(
                "INSERT INTO structured_sources VALUES (?, ?, ?)",
                (source.source_id, source.provenance.content_hash,
                 source.model_dump_json()),
            )

    def get_structured_source(self, source_id: str, content_hash: str) -> StructuredSource | None:
        row = self.connection.execute(
            "SELECT payload_json FROM structured_sources WHERE source_id = ? AND content_hash = ?",
            (source_id, content_hash),
        ).fetchone()
        if row is None:
            return None
        source = StructuredSource.model_validate_json(row["payload_json"])
        if (source.source_id, source.provenance.content_hash) != (source_id, content_hash):
            raise ValueError("stored source identity mismatch")
        return source

    def add_structured_evidence(self, evidence: StructuredEvidence) -> None:
        # Dump/revalidate also checks objects created with model_construct or mutated later.
        evidence = StructuredEvidence.model_validate(evidence.model_dump())
        # BEGIN IMMEDIATE prevents concurrent writers from racing header consistency checks.
        if self.connection.in_transaction:
            raise RuntimeError("structured inserts require an idle connection")
        self.connection.execute("BEGIN IMMEDIATE")
        with self.connection:
            if self.get_structured_source(evidence.source_id, evidence.source_content_hash) is None:
                raise ValueError("structured evidence requires an existing source version")
            rows = self.connection.execute(
                "SELECT * FROM structured_evidence WHERE source_id = ? AND source_content_hash = ? AND table_id = ?",
                (evidence.source_id, evidence.source_content_hash, evidence.table_id),
            )
            for row in rows:
                previous = _structured_evidence(row)
                if previous.table_caption != evidence.table_caption:
                    raise ValueError("table caption conflicts with existing table identity")
                for axis in ("row_header_path", "column_header_path"):
                    old_path, new_path = getattr(previous, axis), getattr(evidence, axis)
                    old = {h.stable_id: (i, h, [p.stable_id for p in old_path[:i]])
                           for i, h in enumerate(old_path)}
                    for i, header in enumerate(new_path):
                        definition = (i, header, [p.stable_id for p in new_path[:i]])
                        if header.stable_id in old and old[header.stable_id] != definition:
                            raise ValueError("header identity conflicts with existing table structure")
                    position = "row_index" if axis == "row_header_path" else "column_index"
                    if getattr(previous, position) == getattr(evidence, position) and old_path != new_path:
                        raise ValueError("axis position has conflicting header paths")
            self.connection.execute(
                "INSERT INTO structured_evidence VALUES (?, ?, ?, ?, ?, ?, ?)",
                (evidence.evidence_id, evidence.source_id, evidence.source_content_hash,
                 evidence.table_id, evidence.row_index, evidence.column_index, evidence.model_dump_json()),
            )

    def get_structured_evidence(self, evidence_id: str) -> StructuredEvidence | None:
        row = self.connection.execute(
            "SELECT * FROM structured_evidence WHERE evidence_id = ?", (evidence_id,)
        ).fetchone()
        return _structured_evidence(row) if row else None

    def structured_evidence_for(self, source_id: str, source_content_hash: str,
                                table_id: str, *, limit: int = 100,
                                offset: int = 0) -> list[StructuredEvidence]:
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("limit must be an integer between 1 and 1000")
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a nonnegative integer")
        rows = self.connection.execute(
            """SELECT * FROM structured_evidence
               WHERE source_id = ? AND source_content_hash = ? AND table_id = ?
               ORDER BY row_index, column_index, evidence_id LIMIT ? OFFSET ?""",
            (source_id, source_content_hash, table_id, limit, offset),
        ).fetchall()
        return [_structured_evidence(row) for row in rows]

    def add_metric_definition(self, definition: MetricDefinition) -> None:
        values = definition.model_dump(mode="json")
        values["provenance_json"] = _json(values.pop("provenance"))
        self.connection.execute(
            """
            INSERT INTO metric_definitions (
                stable_id, metric_name, display_units, canonical_units, scale_type,
                denominator_meaning, improvement_direction, limitations,
                provenance_json, created_at
            ) VALUES (
                :stable_id, :metric_name, :display_units, :canonical_units, :scale_type,
                :denominator_meaning, :improvement_direction, :limitations,
                :provenance_json, :created_at
            )
            """, values,
        )
        self.connection.commit()

    def get_metric_definition(self, stable_id: str) -> MetricDefinition | None:
        row = self.connection.execute(
            "SELECT * FROM metric_definitions WHERE stable_id = ?", (stable_id,)
        ).fetchone()
        return _metric_definition(row) if row else None

    def add_observation(self, observation: MeasurementObservation,
                        transformation: MeasurementTransformation | None = None) -> None:
        observation = MeasurementObservation.model_validate(observation.model_dump())
        if observation.transformation_kind is TransformationKind.DIRECT:
            if transformation is not None:
                raise ValueError("direct observations cannot have transformation lineage")
        elif transformation is None:
            raise ValueError("calculated and derived observations require transformation lineage")
        if transformation is not None:
            if transformation.output_observation_id != observation.stable_id:
                raise ValueError("transformation output must match the observation")
            inputs = [self.get_observation(item.input_observation_id) for item in transformation.inputs]
            if any(item is None for item in inputs):
                raise ValueError("all transformation inputs must already exist")
            self._validate_transformation(observation, transformation, inputs)

        values = observation.model_dump(mode="json")
        window = values.pop("time_window")
        values["value_text"] = _decimal_text(observation.value)
        values.pop("value")
        values["denominator_value_text"] = _decimal_text(observation.denominator_value)
        values.pop("denominator_value")
        values["time_window_start"] = window["utc_start"]
        values["time_window_end"] = window["utc_end"]
        values["source_refs_json"] = _json(values.pop("source_refs"))
        values["evidence_refs_json"] = _json(values.pop("evidence_refs"))
        values["assumptions_json"] = _json(values.pop("assumptions"))
        values["provenance_json"] = _json(values.pop("provenance"))
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO measurement_observations (
                    stable_id, metric_definition_id, knowledge_record_id, value_text,
                    value_basis, transformation_kind, data_origin, denominator_value_text,
                    time_window_start, time_window_end, source_refs_json, evidence_refs_json,
                    producing_run_id, method, assumptions_json, provenance_json, created_at
                ) VALUES (
                    :stable_id, :metric_definition_id, :knowledge_record_id, :value_text,
                    :value_basis, :transformation_kind, :data_origin, :denominator_value_text,
                    :time_window_start, :time_window_end, :source_refs_json, :evidence_refs_json,
                    :producing_run_id, :method, :assumptions_json, :provenance_json, :created_at
                )
                """, values,
            )
            if transformation is not None:
                transformed = transformation.model_dump(mode="json")
                input_values = transformed.pop("inputs")
                transformed["provenance_json"] = _json(transformed.pop("provenance"))
                self.connection.execute(
                    """
                    INSERT INTO measurement_transformations (
                        output_observation_id, operation, formula, method,
                        method_version, provenance_json
                    ) VALUES (
                        :output_observation_id, :operation, :formula, :method,
                        :method_version, :provenance_json
                    )
                    """, transformed,
                )
                self.connection.executemany(
                    """
                    INSERT INTO measurement_transformation_inputs (
                        output_observation_id, input_observation_id, input_role, input_order
                    ) VALUES (?, ?, ?, ?)
                    """,
                    [(observation.stable_id, item["input_observation_id"], item["role"], item["order"])
                     for item in input_values],
                )

    def get_observation(self, stable_id: str) -> MeasurementObservation | None:
        row = self.connection.execute(
            "SELECT * FROM measurement_observations WHERE stable_id = ?", (stable_id,)
        ).fetchone()
        return _measurement_observation(row) if row else None

    def observations_for(self, knowledge_record_id: str) -> list[MeasurementObservation]:
        rows = self.connection.execute(
            "SELECT * FROM measurement_observations WHERE knowledge_record_id = ? "
            "ORDER BY created_at, stable_id", (knowledge_record_id,),
        ).fetchall()
        return [_measurement_observation(row) for row in rows]

    def get_transformation(self, output_observation_id: str) -> MeasurementTransformation | None:
        row = self.connection.execute(
            "SELECT * FROM measurement_transformations WHERE output_observation_id = ?",
            (output_observation_id,),
        ).fetchone()
        if row is None:
            return None
        inputs = self.connection.execute(
            "SELECT input_observation_id, input_role, input_order "
            "FROM measurement_transformation_inputs WHERE output_observation_id = ? "
            "ORDER BY input_order, input_role, input_observation_id",
            (output_observation_id,),
        ).fetchall()
        return _measurement_transformation(row, inputs)

    def add_comparison(self, comparison: ObservationComparison) -> None:
        baseline = self.get_observation(comparison.baseline_observation_id)
        current = self.get_observation(comparison.comparison_observation_id)
        if baseline is None or current is None:
            raise ValueError("comparison observations must already exist")
        self._validate_comparable(baseline, current)
        values = comparison.model_dump(mode="json")
        values["provenance_json"] = _json(values.pop("provenance"))
        self.connection.execute(
            """
            INSERT INTO measurement_comparisons (
                stable_id, baseline_observation_id, comparison_observation_id,
                provenance_json, created_at
            ) VALUES (
                :stable_id, :baseline_observation_id, :comparison_observation_id,
                :provenance_json, :created_at
            )
            """, values,
        )
        self.connection.commit()

    def get_comparison(self, stable_id: str) -> ObservationComparison | None:
        row = self.connection.execute(
            "SELECT * FROM measurement_comparisons WHERE stable_id = ?", (stable_id,)
        ).fetchone()
        return _observation_comparison(row) if row else None

    def _validate_comparable(self, baseline: MeasurementObservation,
                             comparison: MeasurementObservation) -> None:
        if baseline.metric_definition_id != comparison.metric_definition_id:
            raise ValueError("baseline and comparison must use the same metric definition")
        if baseline.knowledge_record_id != comparison.knowledge_record_id:
            raise ValueError("baseline and comparison must evaluate the same knowledge record")
        if baseline.value_basis is not comparison.value_basis:
            raise ValueError("baseline and comparison value bases must match")
        if baseline.data_origin is not comparison.data_origin:
            raise ValueError("baseline and comparison data origins must match")
        if _normalized_method(baseline.method) != _normalized_method(comparison.method):
            raise ValueError("baseline and comparison methods or protocols must match")
        if _normalized_assumptions(baseline.assumptions) != _normalized_assumptions(
            comparison.assumptions
        ):
            raise ValueError("baseline and comparison assumptions must match")
        if baseline.denominator_value != comparison.denominator_value:
            raise ValueError("baseline and comparison denominator values must match")
        if not _comparable_windows(baseline.time_window, comparison.time_window):
            raise ValueError("baseline and comparison time windows must be comparable")

    def _validate_transformation(self, output: MeasurementObservation,
                                 transformation: MeasurementTransformation,
                                 inputs: list[MeasurementObservation | None]) -> None:
        typed_inputs = [item for item in inputs if item is not None]
        bases = {item.value_basis for item in typed_inputs}
        if len(bases) != 1 or output.value_basis not in bases:
            raise ValueError("transformed output must preserve one shared input value basis")
        if any(item.data_origin is DataOrigin.SYNTHETIC for item in typed_inputs):
            if output.data_origin is not DataOrigin.SYNTHETIC:
                raise ValueError("transformations cannot remove synthetic data origin")
        ordered = sorted(zip(transformation.inputs, typed_inputs), key=lambda pair: pair[0].order)
        roles = [item.role for item, _ in ordered]
        if transformation.operation in {
            TransformationOperation.RELATIVE_CHANGE_PERCENT,
            TransformationOperation.PERCENTAGE_POINT_CHANGE,
        }:
            if roles != ["baseline", "comparison"]:
                raise ValueError("change operations require baseline then comparison inputs")
            baseline, comparison = (item for _, item in ordered)
            self._validate_comparable(baseline, comparison)
            source_definition = self.get_metric_definition(baseline.metric_definition_id)
            output_definition = self.get_metric_definition(output.metric_definition_id)
            if source_definition is None or output_definition is None:
                raise ValueError("transformation metric definitions must already exist")
            if transformation.operation is TransformationOperation.RELATIVE_CHANGE_PERCENT:
                if source_definition.scale_type is not MetricScaleType.RATIO:
                    raise ValueError("relative change requires a ratio-scale metric")
                if output_definition.canonical_units != "percent":
                    raise ValueError("relative-change output canonical units must be percent")
                expected = relative_change_percent(baseline.value, comparison.value)
            else:
                if source_definition.canonical_units != "percent":
                    raise ValueError("percentage-point change requires percent-valued inputs")
                if output_definition.canonical_units != "percentage_point":
                    raise ValueError("percentage-point output units must be percentage_point")
                expected = comparison.value - baseline.value
        else:
            if roles != ["numerator", "denominator"]:
                raise ValueError("ratio operations require numerator then denominator inputs")
            numerator, denominator = (item for _, item in ordered)
            numerator_definition = self.get_metric_definition(numerator.metric_definition_id)
            denominator_definition = self.get_metric_definition(denominator.metric_definition_id)
            output_definition = self.get_metric_definition(output.metric_definition_id)
            if numerator_definition is None or denominator_definition is None or output_definition is None:
                raise ValueError("transformation metric definitions must already exist")
            if numerator_definition.canonical_units != denominator_definition.canonical_units:
                raise ValueError("ratio input canonical units must be compatible")
            if numerator_definition.denominator_meaning != denominator_definition.denominator_meaning:
                raise ValueError("ratio input denominator semantics must match")
            if output_definition.canonical_units != "ratio":
                raise ValueError("ratio output canonical units must be ratio")
            expected = ratio(numerator.value, denominator.value)
        if output.value != expected:
            raise ValueError("transformed observation value does not match its declared operation")

    def close(self) -> None:
        self.connection.close()


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _knowledge_record(row: sqlite3.Row) -> KnowledgeRecord:
    values = dict(row)
    values["provenance"] = json.loads(values.pop("provenance_json"))
    values["source_refs"] = json.loads(values.pop("source_refs_json"))
    values["evidence_refs"] = json.loads(values.pop("evidence_refs_json"))
    return KnowledgeRecord.model_validate(values)


def _knowledge_relationship(row: sqlite3.Row) -> KnowledgeRelationship:
    values = dict(row)
    values["provenance"] = json.loads(values.pop("provenance_json"))
    return KnowledgeRelationship.model_validate(values)


def _residual(row: sqlite3.Row, record_ids: list[str]) -> ResidualRecord:
    values = dict(row)
    values["knowledge_record_ids"] = record_ids
    values["source_refs"] = json.loads(values.pop("source_refs_json"))
    values["evidence_refs"] = json.loads(values.pop("evidence_refs_json"))
    return ResidualRecord.model_validate(values)



def _structured_evidence(row: sqlite3.Row) -> StructuredEvidence:
    evidence = StructuredEvidence.model_validate_json(row["payload_json"])
    for field in ("evidence_id", "source_id", "source_content_hash", "table_id", "row_index", "column_index"):
        if getattr(evidence, field) != row[field]:
            raise ValueError("stored structured evidence identity mismatch")
    return evidence


def _decimal_text(value) -> str | None:
    return None if value is None else format(value, "f")


def _metric_definition(row: sqlite3.Row) -> MetricDefinition:
    values = dict(row)
    values["provenance"] = json.loads(values.pop("provenance_json"))
    return MetricDefinition.model_validate(values)


def _measurement_observation(row: sqlite3.Row) -> MeasurementObservation:
    values = dict(row)
    values["value"] = values.pop("value_text")
    values["denominator_value"] = values.pop("denominator_value_text")
    values["time_window"] = {
        "utc_start": values.pop("time_window_start"),
        "utc_end": values.pop("time_window_end"),
    }
    values["source_refs"] = json.loads(values.pop("source_refs_json"))
    values["evidence_refs"] = json.loads(values.pop("evidence_refs_json"))
    values["assumptions"] = json.loads(values.pop("assumptions_json"))
    values["provenance"] = json.loads(values.pop("provenance_json"))
    return MeasurementObservation.model_validate(values)


def _measurement_transformation(row: sqlite3.Row,
                                inputs: list[sqlite3.Row]) -> MeasurementTransformation:
    values = dict(row)
    values["provenance"] = json.loads(values.pop("provenance_json"))
    values["inputs"] = [{
        "input_observation_id": item["input_observation_id"],
        "role": item["input_role"],
        "order": item["input_order"],
    } for item in inputs]
    return MeasurementTransformation.model_validate(values)


def _observation_comparison(row: sqlite3.Row) -> ObservationComparison:
    values = dict(row)
    values["provenance"] = json.loads(values.pop("provenance_json"))
    return ObservationComparison.model_validate(values)


def _comparable_windows(first: MeasurementTimeWindow, second: MeasurementTimeWindow) -> bool:
    if first.utc_start is None or second.utc_start is None:
        return first.utc_start is None and second.utc_start is None
    return (first.utc_end - first.utc_start) == (second.utc_end - second.utc_start)


def _normalized_method(method: str | None) -> str | None:
    if method is None:
        return None
    normalized = canonical_metadata_text(method).casefold()
    if not normalized:
        raise ValueError("comparison methods or protocols must not be blank")
    return normalized


def _normalized_assumptions(assumptions: list[str]) -> frozenset[str]:
    return frozenset(
        normalized
        for item in assumptions
        if (normalized := canonical_metadata_text(item).casefold())
    )
