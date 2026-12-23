import tempfile
import unittest
import json
import sqlite3
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from neuron_workbench.capabilities import CapabilityDenied, CapabilitySet, ORCHESTRATOR_CAPABILITIES
from neuron_workbench.models import (
    AuditResult, AuditStatus, Capability, Claim, DataOrigin, EpistemicStatus,
    ImprovementDirection, KnowledgeRecord, KnowledgeRecordType, KnowledgeRelationship,
    KnowledgeRelationshipType, MeasurementObservation, MeasurementTimeWindow,
    MeasurementTransformation, MemoryRecord, MemoryType, MetricDefinition, MetricScaleType,
    ObservationComparison, ProvisionalFinding, ResidualRecord, ResidualType,
    TransformationInput, TransformationKind, TransformationOperation, ValueBasis,
    VerificationState, ratio, relative_change_percent,
)
from neuron_workbench.storage.cache import SourceCache
from neuron_workbench.storage.memory import MemoryStore
from neuron_workbench.storage.runs import RunStore
from neuron_workbench.storage.events import EventLogger
from acceptance_fixtures import seed_legacy_memory


def finding(status: AuditStatus) -> ProvisionalFinding:
    claim = Claim(
        claim_id="C001", statement="A verified fact", source_ids=["S001"],
        evidence_ids=["E001"], confidence=0.8,
    )
    return ProvisionalFinding(
        claim=claim,
        audit=AuditResult(claim_id="C001", status=status, rationale="Checked"),
    )


class StorageTests(unittest.TestCase):
    def test_run_store_is_immutable(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = RunStore(Path(temporary), "RUN-1", ORCHESTRATOR_CAPABILITIES)
            store.write_json("task.json", {"question": "why"})
            with self.assertRaises(FileExistsError):
                store.write_json("task.json", {"question": "changed"})

    def test_run_store_serializes_model_lists_as_objects(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = RunStore(Path(temporary), "RUN-1", ORCHESTRATOR_CAPABILITIES)
            store.write_json("claims.json", [finding(AuditStatus.PASS).claim])
            saved = json.loads((store.path / "claims.json").read_text(encoding="utf-8"))
            self.assertEqual(saved[0]["claim_id"], "C001")

    def test_markdown_artifact_preserves_unicode_for_windows_consumers(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = RunStore(Path(temporary), "RUN-1", ORCHESTRATOR_CAPABILITIES)
            expected = "C001 \u2014 PASS"
            store.write_text("final.md", expected + "\n")
            raw = (store.path / "final.md").read_bytes()
            self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))
            self.assertIn(b"\xe2\x80\x94", raw)
            decoded = raw.decode("utf-8-sig")
            self.assertEqual(decoded.splitlines(), [expected])
            self.assertNotIn("\u00e2\u20ac\u201d", decoded)

    def test_run_id_cannot_escape_run_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                RunStore(Path(temporary), "../outside", ORCHESTRATOR_CAPABILITIES)

    def test_cache_reports_hit(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = SourceCache(Path(temporary), ORCHESTRATOR_CAPABILITIES)
            _, first_hit = cache.put("same", {"url": "https://example.test"})
            _, second_hit = cache.put("same", {"url": "https://example.test"})
            self.assertFalse(first_hit)
            self.assertTrue(second_hit)

    def test_cache_rejects_content_mismatched_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = SourceCache(root, ORCHESTRATOR_CAPABILITIES)
            digest = cache.content_hash("expected")
            (root / f"{digest}.json").write_text(
                json.dumps({"content_hash": digest, "content": "unrelated"}), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                cache.put("expected", {})

    def test_capability_is_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(CapabilityDenied):
                RunStore(Path(temporary), "RUN-1", CapabilitySet(frozenset({Capability.READ_SOURCE})))

    def test_event_logger_rejects_unapproved_sensitive_fields(self):
        with tempfile.TemporaryDirectory() as temporary:
            logger = EventLogger(Path(temporary) / "events.jsonl", ORCHESTRATOR_CAPABILITIES)
            with self.assertRaises(ValueError):
                logger.emit("MODEL_REQUEST", provider="ollama", role="verifier", prompt="secret")
            with self.assertRaises(ValueError):
                logger.emit("ERROR", error_type="AdapterError", credentials="secret")

    def test_only_passed_finding_can_be_promoted(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = MemoryStore(Path(temporary) / "memory.db", ORCHESTRATOR_CAPABILITIES)
            record = MemoryRecord(
                id="M001", type=MemoryType.FINDING, statement="A verified fact",
                why="The verifier found direct support.", project="test",
                source_run_id="RUN-1", source_claim_id="C001",
                confidence=0.8, importance=0.7,
            )
            for rejected_status in (AuditStatus.FAIL, AuditStatus.UNCERTAIN):
                with self.assertRaises(ValueError):
                    store.promote(finding(rejected_status), record)
            with self.assertRaisesRegex(ValueError, "human acceptance"):
                store.promote(finding(AuditStatus.PASS), record)
            seed_legacy_memory(store, finding(AuditStatus.PASS), record)
            self.assertEqual(store.search("verified", project="test")[0]["id"], "M001")
            store.close()

    def test_structured_knowledge_coexists_with_phase_one_memory(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = MemoryStore(Path(temporary) / "memory.db", ORCHESTRATOR_CAPABILITIES)
            legacy = MemoryRecord(
                id="M001", type=MemoryType.FINDING, statement="Legacy verified fact",
                why="Verified", project="test", source_run_id="RUN-1",
                source_claim_id="C001", confidence=0.8, importance=0.5,
            )
            seed_legacy_memory(store, finding(AuditStatus.PASS), legacy)
            record = knowledge_record("K001", "Structured durable fact")
            store.add_knowledge_record(record)
            self.assertEqual(store.search("Legacy")[0]["id"], "M001")
            self.assertEqual(store.get_knowledge_record("K001"), record)
            store.close()

    def test_stable_record_ids_are_unique_and_history_is_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = MemoryStore(Path(temporary) / "memory.db", ORCHESTRATOR_CAPABILITIES)
            old = knowledge_record("K001", "Original explanation")
            new = knowledge_record("K002", "Refined explanation")
            store.add_knowledge_record(old)
            with self.assertRaises(sqlite3.IntegrityError):
                store.add_knowledge_record(old)
            store.add_knowledge_record(new)
            store.add_knowledge_relationship(KnowledgeRelationship(
                stable_id="R001", source_record_id="K002", target_record_id="K001",
                relationship_type=KnowledgeRelationshipType.SUPERSEDES,
                provenance={"review": "AUDIT-2"},
            ))
            self.assertEqual(store.get_knowledge_record("K001"), old)
            self.assertEqual(store.relationships_for("K001", direction="outgoing"), [])
            self.assertEqual(store.relationships_for("K001", direction="incoming")[0].stable_id, "R001")
            self.assertEqual(store.relationships_for("K002", direction="outgoing")[0].target_record_id, "K001")
            store.close()

    def test_residual_is_first_class_and_linked_to_record(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = MemoryStore(Path(temporary) / "memory.db", ORCHESTRATOR_CAPABILITIES)
            store.add_knowledge_record(knowledge_record("K001", "Partially supported claim"))
            store.add_knowledge_record(knowledge_record("K002", "Dependent claim"))
            residual = ResidualRecord(
                stable_id="X001", residual_type=ResidualType.MISSING_EVIDENCE,
                statement="No independent replication was found.",
                knowledge_record_ids=["K001", "K002"], evidence_refs=["E001"],
                producing_run_id="RUN-1", verification_ref="AUDIT-1",
            )
            store.add_residual(residual)
            self.assertEqual(store.residuals_for("K001"), [residual])
            self.assertEqual(store.residuals_for("K002"), [residual])
            store.close()

    def test_text_search_is_bounded_literal_and_filterable(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = MemoryStore(Path(temporary) / "memory.db", ORCHESTRATOR_CAPABILITIES)
            store.add_knowledge_record(knowledge_record("K001", "Alpha 100% measured result"))
            store.add_knowledge_record(KnowledgeRecord(
                stable_id="K002", record_type=KnowledgeRecordType.QUESTION,
                epistemic_status=EpistemicStatus.UNKNOWN,
                verification_state=VerificationState.CANDIDATE,
                statement="Which alpha mechanism remains?", producing_run_id="RUN-1",
            ))
            self.assertEqual([item.stable_id for item in store.search_knowledge("100%")], ["K001"])
            questions = store.search_knowledge("alpha", record_type="QUESTION", limit=1)
            self.assertEqual([item.stable_id for item in questions], ["K002"])
            store.close()

    def test_dependency_graph_traversal_and_contradictions_survive_reopen(self):
        with tempfile.TemporaryDirectory() as temporary:
            database = Path(temporary) / "memory.db"
            store = MemoryStore(database, ORCHESTRATOR_CAPABILITIES)
            records = [
                knowledge_record("ROOT", "Shared-root assumption"),
                knowledge_record("H1", "First dependent hypothesis"),
                knowledge_record("H2", "Second dependent hypothesis"),
                knowledge_record("H3", "Third dependent hypothesis"),
                knowledge_record("C1", "Contradicting record"),
            ]
            for record in records:
                store.add_knowledge_record(record)
            relationships = [
                knowledge_relationship("D1", "H1", "H2", KnowledgeRelationshipType.DEPENDS_ON),
                knowledge_relationship("D2", "H2", "ROOT", KnowledgeRelationshipType.DEPENDS_ON),
                knowledge_relationship("D3", "H3", "ROOT", KnowledgeRelationshipType.DEPENDS_ON),
                knowledge_relationship("C2", "C1", "ROOT", KnowledgeRelationshipType.CONTRADICTS),
            ]
            for relationship in relationships:
                store.add_knowledge_relationship(relationship)
            before = {record.stable_id: record for record in records}
            store.close()

            store = MemoryStore(database, ORCHESTRATOR_CAPABILITIES, initialize=False)
            self.assertEqual(
                [item.stable_id for item in store.dependencies_for("H1")], ["D1", "D2"]
            )
            reverse = store.dependents_for("ROOT")
            self.assertEqual({item.source_record_id for item in reverse}, {"H1", "H2", "H3"})
            contradiction = store.contradictions_for("ROOT")
            self.assertEqual([item.stable_id for item in contradiction], ["C2"])
            self.assertEqual(contradiction[0].source_record_id, "C1")
            self.assertEqual(contradiction[0].target_record_id, "ROOT")
            self.assertEqual(contradiction[0].provenance, {"fixture": "shared-root"})
            self.assertEqual(
                {stable_id: store.get_knowledge_record(stable_id) for stable_id in before}, before
            )
            store.close()

    def test_dependency_traversal_is_cycle_safe(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = MemoryStore(Path(temporary) / "memory.db", ORCHESTRATOR_CAPABILITIES)
            store.add_knowledge_record(knowledge_record("K001", "First record"))
            store.add_knowledge_record(knowledge_record("K002", "Second record"))
            store.add_knowledge_relationship(knowledge_relationship(
                "R001", "K001", "K002", KnowledgeRelationshipType.DEPENDS_ON
            ))
            store.add_knowledge_relationship(knowledge_relationship(
                "R002", "K002", "K001", KnowledgeRelationshipType.DEPENDS_ON
            ))
            self.assertEqual(
                [item.stable_id for item in store.dependencies_for("K001")], ["R001", "R002"]
            )
            store.close()

    def test_quantified_reality_preserves_synthetic_lineage_after_reopen(self):
        with tempfile.TemporaryDirectory() as temporary:
            database = Path(temporary) / "memory.db"
            store = MemoryStore(database, ORCHESTRATOR_CAPABILITIES)
            hypothesis = KnowledgeRecord(
                stable_id="H-COMPUTE-LEVERAGE", record_type=KnowledgeRecordType.HYPOTHESIS,
                epistemic_status=EpistemicStatus.HYPOTHESIS,
                verification_state=VerificationState.CANDIDATE,
                statement="Bottleneck discovery improves verified output per compute.",
                source_refs=["discussion:3dprint-additive-economics"],
            )
            store.add_knowledge_record(hypothesis)
            definitions = [
                metric("M-COMPUTE", "Compute", "compute units", "compute_unit",
                       "fixed 100-task synthetic benchmark", ImprovementDirection.LOWER_IS_BETTER),
                metric("M-QUALITY", "Verified success rate", "% verified", "percent",
                       "fixed 100-task synthetic benchmark", ImprovementDirection.HIGHER_IS_BETTER),
                metric("M-COMPUTE-DELTA", "Relative compute change", "%", "percent",
                       "relative change over fixed 100-task synthetic benchmark",
                       ImprovementDirection.LOWER_IS_BETTER),
                metric("M-QUALITY-PP", "Verified-success change", "percentage points",
                       "percentage_point", "fixed 100-task synthetic benchmark",
                       ImprovementDirection.HIGHER_IS_BETTER),
                metric("M-QUALITY-REL", "Relative verified-success change", "%", "percent",
                       "relative change over fixed 100-task synthetic benchmark",
                       ImprovementDirection.HIGHER_IS_BETTER),
                metric("M-LEVERAGE", "Synthetic leverage proxy", "x", "ratio",
                       "quality relative change divided by compute relative change",
                       ImprovementDirection.HIGHER_IS_BETTER,
                       "Synthetic derived proxy; it is not evidence that the hypothesis is true."),
            ]
            for definition in definitions:
                store.add_metric_definition(definition)

            baseline_window = MeasurementTimeWindow(
                utc_start=datetime(2026, 9, 8, 0, tzinfo=timezone.utc),
                utc_end=datetime(2026, 9, 8, 1, tzinfo=timezone.utc),
            )
            comparison_window = MeasurementTimeWindow(
                utc_start=datetime(2026, 9, 8, 1, tzinfo=timezone.utc),
                utc_end=datetime(2026, 9, 8, 2, tzinfo=timezone.utc),
            )
            direct = [
                observation("O-COMPUTE-BASE", "M-COMPUTE", "100", baseline_window),
                observation("O-COMPUTE-NEW", "M-COMPUTE", "105", comparison_window),
                observation("O-QUALITY-BASE", "M-QUALITY", "72", baseline_window),
                observation("O-QUALITY-NEW", "M-QUALITY", "79", comparison_window),
            ]
            for item in direct:
                store.add_observation(item)
            store.add_comparison(ObservationComparison(
                stable_id="CMP-COMPUTE", baseline_observation_id="O-COMPUTE-BASE",
                comparison_observation_id="O-COMPUTE-NEW", provenance={"fixture": "v0.6"},
            ))
            store.add_comparison(ObservationComparison(
                stable_id="CMP-QUALITY", baseline_observation_id="O-QUALITY-BASE",
                comparison_observation_id="O-QUALITY-NEW", provenance={"fixture": "v0.6"},
            ))

            compute_delta = relative_change_percent(Decimal("100"), Decimal("105"))
            quality_relative = relative_change_percent(Decimal("72"), Decimal("79"))
            quality_points = Decimal("79") - Decimal("72")
            leverage = ratio(quality_relative, compute_delta)
            outputs = [
                (calculated("O-COMPUTE-DELTA", "M-COMPUTE-DELTA", compute_delta),
                 transformation("O-COMPUTE-DELTA", TransformationOperation.RELATIVE_CHANGE_PERCENT,
                                "(comparison - baseline) / baseline * 100",
                                [("O-COMPUTE-BASE", "baseline", 1),
                                 ("O-COMPUTE-NEW", "comparison", 2)])),
                (calculated("O-QUALITY-POINTS", "M-QUALITY-PP", quality_points),
                 transformation("O-QUALITY-POINTS", TransformationOperation.PERCENTAGE_POINT_CHANGE,
                                "comparison - baseline",
                                [("O-QUALITY-BASE", "baseline", 1),
                                 ("O-QUALITY-NEW", "comparison", 2)])),
                (calculated("O-QUALITY-REL", "M-QUALITY-REL", quality_relative),
                 transformation("O-QUALITY-REL", TransformationOperation.RELATIVE_CHANGE_PERCENT,
                                "(comparison - baseline) / baseline * 100",
                                [("O-QUALITY-BASE", "baseline", 1),
                                 ("O-QUALITY-NEW", "comparison", 2)])),
            ]
            for output, lineage in outputs:
                store.add_observation(output, lineage)
            leverage_observation = calculated(
                "O-LEVERAGE", "M-LEVERAGE", leverage, TransformationKind.DERIVED
            )
            store.add_observation(
                leverage_observation,
                transformation(
                    "O-LEVERAGE", TransformationOperation.RATIO,
                    "quality_relative_change / compute_relative_change",
                    [("O-QUALITY-REL", "numerator", 1),
                     ("O-COMPUTE-DELTA", "denominator", 2)],
                ),
            )
            before_hypothesis = store.get_knowledge_record("H-COMPUTE-LEVERAGE")
            store.close()

            store = MemoryStore(database, ORCHESTRATOR_CAPABILITIES, initialize=False)
            self.assertEqual(store.get_observation("O-COMPUTE-DELTA").value, Decimal("5"))
            self.assertEqual(store.get_observation("O-QUALITY-POINTS").value, Decimal("7"))
            self.assertEqual(
                store.get_observation("O-QUALITY-REL").value,
                Decimal("9.722222222222222222222222222"),
            )
            self.assertEqual(
                store.get_observation("O-LEVERAGE").value,
                Decimal("1.944444444444444444444444444"),
            )
            persisted_input = store.get_observation("O-QUALITY-BASE")
            self.assertEqual(persisted_input.denominator_value, Decimal("100"))
            self.assertEqual(persisted_input.value_basis, ValueBasis.ESTIMATED)
            self.assertEqual(persisted_input.data_origin, DataOrigin.SYNTHETIC)
            self.assertEqual(persisted_input.time_window, baseline_window)
            self.assertEqual(
                [item.input_observation_id for item in store.get_transformation("O-LEVERAGE").inputs],
                ["O-QUALITY-REL", "O-COMPUTE-DELTA"],
            )
            self.assertEqual(store.get_comparison("CMP-QUALITY").baseline_observation_id,
                             "O-QUALITY-BASE")
            self.assertTrue(all(
                item.knowledge_record_id == "H-COMPUTE-LEVERAGE"
                for item in store.observations_for("H-COMPUTE-LEVERAGE")
            ))
            self.assertEqual(store.get_knowledge_record("H-COMPUTE-LEVERAGE"), before_hypothesis)
            self.assertEqual(before_hypothesis.verification_state, VerificationState.CANDIDATE)
            store.close()

    def test_transformed_observations_reject_missing_or_mixed_basis_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = MemoryStore(Path(temporary) / "memory.db", ORCHESTRATOR_CAPABILITIES)
            store.add_knowledge_record(knowledge_record(
                "H-COMPUTE-LEVERAGE", "Measured subject"
            ))
            store.add_metric_definition(metric(
                "M001", "Metric", "%", "percent", "same benchmark",
                ImprovementDirection.HIGHER_IS_BETTER,
            ))
            store.add_metric_definition(metric(
                "M002", "Delta", "%", "percent", "same benchmark",
                ImprovementDirection.HIGHER_IS_BETTER,
            ))
            with self.assertRaises(ValueError):
                store.add_observation(
                    calculated("OUT-MISSING", "M002", Decimal("1")),
                    transformation(
                        "OUT-MISSING", TransformationOperation.RELATIVE_CHANGE_PERCENT,
                        "delta", [("MISSING", "baseline", 1), ("ALSO-MISSING", "comparison", 2)],
                    ),
                )
            estimated = observation("EST", "M001", "10", MeasurementTimeWindow())
            measured = MeasurementObservation(
                stable_id="MEASURED", metric_definition_id="M001",
                knowledge_record_id="H-COMPUTE-LEVERAGE",
                value=Decimal("11"), value_basis=ValueBasis.MEASURED,
                transformation_kind=TransformationKind.DIRECT, data_origin=DataOrigin.EMPIRICAL,
                denominator_value=Decimal("100"), source_refs=["S001"], method="protocol-v1",
            )
            store.add_observation(estimated)
            store.add_observation(measured)
            with self.assertRaises(ValueError):
                store.add_observation(
                    calculated("OUT-MIXED", "M002", Decimal("10")),
                    transformation(
                        "OUT-MIXED", TransformationOperation.RELATIVE_CHANGE_PERCENT,
                        "delta", [("EST", "baseline", 1), ("MEASURED", "comparison", 2)],
                    ),
                )
            self.assertIsNone(store.get_observation("OUT-MIXED"))
            store.close()

    def test_comparisons_require_epistemically_compatible_observations(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = MemoryStore(Path(temporary) / "memory.db", ORCHESTRATOR_CAPABILITIES)
            store.add_knowledge_record(knowledge_record("K-SUBJECT", "Primary subject"))
            store.add_knowledge_record(knowledge_record("K-OTHER", "Different subject"))
            store.add_metric_definition(metric(
                "M-COMPARE", "Comparable metric", "units", "unit",
                "same population", ImprovementDirection.HIGHER_IS_BETTER,
            ))
            baseline = comparable_observation("BASE")
            store.add_observation(baseline)

            incompatible = {
                "basis": comparable_observation(
                    "DIFF-BASIS", value_basis=ValueBasis.MEASURED,
                    data_origin=DataOrigin.EMPIRICAL, method="protocol-v1", assumptions=[],
                ),
                "origin": comparable_observation(
                    "DIFF-ORIGIN", data_origin=DataOrigin.DOCUMENTARY,
                ),
                "method": comparable_observation(
                    "DIFF-METHOD", method="protocol-v2",
                ),
                "assumptions": comparable_observation(
                    "DIFF-ASSUMPTIONS", assumptions=["Different sampling assumption"],
                ),
                "subject": comparable_observation(
                    "DIFF-SUBJECT", knowledge_record_id="K-OTHER",
                ),
            }
            for label, candidate in incompatible.items():
                store.add_observation(candidate)
                with self.subTest(label=label), self.assertRaises(ValueError):
                    store.add_comparison(ObservationComparison(
                        stable_id=f"CMP-{label.upper()}",
                        baseline_observation_id="BASE",
                        comparison_observation_id=candidate.stable_id,
                        provenance={"fixture": "comparison compatibility"},
                    ))

            valid = comparable_observation(
                "VALID", method="  Protocol-V1  ",
                assumptions=["FIXED sampling assumption"],
            )
            store.add_observation(valid)
            accepted = ObservationComparison(
                stable_id="CMP-VALID", baseline_observation_id="BASE",
                comparison_observation_id="VALID",
                provenance={"fixture": "comparison compatibility"},
            )
            store.add_comparison(accepted)
            self.assertEqual(store.get_comparison("CMP-VALID"), accepted)
            store.close()

    def test_comparison_rejects_whitespace_only_methods_defensively(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = MemoryStore(Path(temporary) / "memory.db", ORCHESTRATOR_CAPABILITIES)
            invalid_baseline = MeasurementObservation.model_construct(
                **{**comparable_observation("BASE").__dict__, "method": " "},
            )
            invalid_comparison = MeasurementObservation.model_construct(
                **{**comparable_observation("CURRENT").__dict__, "method": "\t"},
            )
            attempted = ObservationComparison(
                stable_id="CMP-WHITESPACE", baseline_observation_id="BASE",
                comparison_observation_id="CURRENT",
                provenance={"fixture": "defensive metadata validation"},
            )
            with patch.object(
                store, "get_observation", side_effect=[invalid_baseline, invalid_comparison]
            ), self.assertRaises(ValueError):
                store.add_comparison(attempted)
            self.assertIsNone(store.get_comparison("CMP-WHITESPACE"))
            store.close()

    def test_persistence_and_comparison_reject_invisible_only_methods(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = MemoryStore(Path(temporary) / "memory.db", ORCHESTRATOR_CAPABILITIES)
            store.add_knowledge_record(knowledge_record("K-SUBJECT", "Primary subject"))
            store.add_metric_definition(metric(
                "M-COMPARE", "Comparable metric", "units", "unit",
                "same population", ImprovementDirection.HIGHER_IS_BETTER,
            ))
            for index, method in enumerate((
                "\ufe0f", "\ufe0e", " \t\ufe0f ", "\u200b\ufe0e",
            )):
                stable_id = f"INVALID-{index}"
                invalid = MeasurementObservation.model_construct(
                    **{**comparable_observation(stable_id).__dict__, "method": method},
                )
                with self.subTest(persistence_method=repr(method)), self.assertRaises(ValueError):
                    store.add_observation(invalid)
                self.assertIsNone(store.get_observation(stable_id))

            invalid_baseline = MeasurementObservation.model_construct(
                **{**comparable_observation("BASE").__dict__, "method": "\ufe0f"},
            )
            invalid_comparison = MeasurementObservation.model_construct(
                **{**comparable_observation("CURRENT").__dict__, "method": " \u200b\ufe0e "},
            )
            attempted = ObservationComparison(
                stable_id="CMP-INVISIBLE", baseline_observation_id="BASE",
                comparison_observation_id="CURRENT",
                provenance={"fixture": "defensive invisible metadata validation"},
            )
            with patch.object(
                store, "get_observation", side_effect=[invalid_baseline, invalid_comparison]
            ), self.assertRaises(ValueError):
                store.add_comparison(attempted)
            self.assertIsNone(store.get_comparison("CMP-INVISIBLE"))

            visible = comparable_observation("VISIBLE")
            visible_with_selector = MeasurementObservation(
                **{**visible.model_dump(), "method": "Prótocöl\ufe0f v1"}
            )
            store.add_observation(visible_with_selector)
            self.assertEqual(store.get_observation("VISIBLE").method, "Prótocöl v1")
            store.close()


def knowledge_record(stable_id: str, statement: str) -> KnowledgeRecord:
    return KnowledgeRecord(
        stable_id=stable_id, record_type=KnowledgeRecordType.CLAIM,
        epistemic_status=EpistemicStatus.OBSERVED,
        verification_state=VerificationState.ACCEPTED,
        statement=statement, source_refs=["S001"], evidence_refs=["E001"],
        producing_run_id="RUN-1", verification_ref="AUDIT-1",
    )


def knowledge_relationship(stable_id: str, source: str, target: str,
                           relationship_type: KnowledgeRelationshipType) -> KnowledgeRelationship:
    return KnowledgeRelationship(
        stable_id=stable_id, source_record_id=source, target_record_id=target,
        relationship_type=relationship_type, provenance={"fixture": "shared-root"},
    )


def metric(stable_id: str, name: str, display_units: str, canonical_units: str,
           denominator_meaning: str, direction: ImprovementDirection,
           limitations: str = "Illustrative fixed benchmark only.") -> MetricDefinition:
    return MetricDefinition(
        stable_id=stable_id, metric_name=name, display_units=display_units,
        canonical_units=canonical_units, scale_type=MetricScaleType.RATIO,
        denominator_meaning=denominator_meaning, improvement_direction=direction,
        limitations=limitations, provenance={"fixture": "v0.6"},
    )


def observation(stable_id: str, metric_id: str, value: str,
                window: MeasurementTimeWindow) -> MeasurementObservation:
    return MeasurementObservation(
        stable_id=stable_id, metric_definition_id=metric_id,
        knowledge_record_id="H-COMPUTE-LEVERAGE", value=Decimal(value),
        value_basis=ValueBasis.ESTIMATED, transformation_kind=TransformationKind.DIRECT,
        data_origin=DataOrigin.SYNTHETIC, denominator_value=Decimal("100"),
        time_window=window, source_refs=["discussion:3dprint-additive-economics"],
        assumptions=["Illustrative fixed 100-task benchmark"], provenance={"fixture": "v0.6"},
    )


def calculated(stable_id: str, metric_id: str, value: Decimal,
               kind: TransformationKind = TransformationKind.CALCULATED) -> MeasurementObservation:
    return MeasurementObservation(
        stable_id=stable_id, metric_definition_id=metric_id,
        knowledge_record_id="H-COMPUTE-LEVERAGE", value=value,
        value_basis=ValueBasis.ESTIMATED, transformation_kind=kind,
        data_origin=DataOrigin.SYNTHETIC, denominator_value=Decimal("100"),
        producing_run_id="RUN-V0.6-ILLUSTRATIVE", method="exact decimal arithmetic",
        assumptions=["Inputs are illustrative, not measured"], provenance={"fixture": "v0.6"},
    )


def comparable_observation(
    stable_id: str, *, value_basis: ValueBasis = ValueBasis.ESTIMATED,
    data_origin: DataOrigin = DataOrigin.EMPIRICAL, method: str = "protocol-v1",
    assumptions: list[str] | None = None, knowledge_record_id: str = "K-SUBJECT",
) -> MeasurementObservation:
    return MeasurementObservation(
        stable_id=stable_id, metric_definition_id="M-COMPARE",
        knowledge_record_id=knowledge_record_id, value=Decimal("10"),
        value_basis=value_basis, transformation_kind=TransformationKind.DIRECT,
        data_origin=data_origin, denominator_value=Decimal("100"),
        source_refs=["S-COMPARE"], method=method,
        assumptions=assumptions or ["Fixed sampling assumption"],
    )


def transformation(output_id: str, operation: TransformationOperation, formula: str,
                   inputs: list[tuple[str, str, int]]) -> MeasurementTransformation:
    return MeasurementTransformation(
        output_observation_id=output_id, operation=operation, formula=formula,
        method="exact decimal arithmetic", method_version="1",
        provenance={"fixture": "v0.6"},
        inputs=[TransformationInput(
            input_observation_id=input_id, role=role, order=order
        ) for input_id, role, order in inputs],
    )


if __name__ == "__main__":
    unittest.main()
