import tempfile
import unittest
from pathlib import Path

from neuron_workbench.capabilities import ORCHESTRATOR_CAPABILITIES
from neuron_workbench.context import ContextCompiler, ContextLimits
from neuron_workbench.models import (
    EpistemicStatus, KnowledgeRecord, KnowledgeRecordType, KnowledgeRelationship,
    KnowledgeRelationshipType, VerificationState,
)
from neuron_workbench.storage.memory import MemoryStore


TASK = "How can Neuron improve verified output without simply increasing model compute?"


def database_contents(connection):
    """Schema text and every table's rows, compared instead of iterdump() (see test_structured_evidence)."""
    schema = connection.execute("SELECT type, name, sql FROM sqlite_master ORDER BY name").fetchall()
    tables = [name for kind, name, _ in schema if kind == "table"]
    return schema, {name: connection.execute(f'SELECT * FROM "{name}"').fetchall() for name in tables}


class ContextCompilerTests(unittest.TestCase):
    def test_compute_context_is_selected_without_ids_and_unrelated_record_is_excluded(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = MemoryStore(Path(temporary) / "memory.db", ORCHESTRATOR_CAPABILITIES)
            provenance = {
                "discussion": "3DPrint/Additive Economics",
                "date": "2026-09-08",
            }
            records = [
                record(
                    "H-COMPUTE", KnowledgeRecordType.HYPOTHESIS,
                    "Neuron can improve verified output per compute by finding leverage points.",
                    provenance,
                ),
                record(
                    "Q-BOTTLENECK", KnowledgeRecordType.QUESTION,
                    "Which bottleneck constrains verified output quality?", provenance,
                ),
                record(
                    "C-MORE-COMPUTE", KnowledgeRecordType.CLAIM,
                    "Additional capacity is always the primary quality driver.", provenance,
                ),
                record(
                    "F-WASTED-COMPUTE", KnowledgeRecordType.FAILURE,
                    "Increasing model compute without locating the constraint wasted compute.",
                    provenance,
                ),
                record(
                    "UNRELATED", KnowledgeRecordType.CLAIM,
                    "Office chair upholstery is blue.", {"source": "facilities"},
                ),
            ]
            for item in records:
                store.add_knowledge_record(item)
            store.add_knowledge_relationship(link(
                "R-DEP", "H-COMPUTE", "Q-BOTTLENECK",
                KnowledgeRelationshipType.DEPENDS_ON, provenance,
            ))
            store.add_knowledge_relationship(link(
                "R-CONTRA", "C-MORE-COMPUTE", "H-COMPUTE",
                KnowledgeRelationshipType.CONTRADICTS, provenance,
            ))
            store.add_knowledge_relationship(link(
                "R-FAIL", "F-WASTED-COMPUTE", "H-COMPUTE",
                KnowledgeRelationshipType.SUPPORTS, provenance,
            ))
            before = database_contents(store.connection)

            limits = ContextLimits(max_serialized_characters=10_000)
            compiler = ContextCompiler(store, limits)
            packet = compiler.compile(TASK)
            repeated = compiler.compile(TASK)

            self.assertEqual(packet.serialized(), repeated.serialized())
            self.assertIn("H-COMPUTE", {item.stable_id for item in packet.matching_records})
            self.assertEqual(
                [(item.relationship.stable_id, item.record.stable_id)
                 for item in packet.direct_dependencies],
                [("R-DEP", "Q-BOTTLENECK")],
            )
            self.assertEqual(
                [(item.relationship.stable_id, item.record.stable_id)
                 for item in packet.direct_contradictions],
                [("R-CONTRA", "C-MORE-COMPUTE")],
            )
            self.assertIn("F-WASTED-COMPUTE", {
                item.stable_id for item in packet.relevant_failures
            })
            selected = packet.serialized()
            self.assertIn("3DPrint/Additive Economics", selected)
            self.assertIn("discussion:3dprint-additive-economics", selected)
            self.assertNotIn("UNRELATED", selected)
            self.assertLessEqual(packet.serialized_character_count, 10_000)
            self.assertEqual(before, database_contents(store.connection))
            store.close()

    def test_count_and_serialized_character_limits_are_strict(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = MemoryStore(Path(temporary) / "memory.db", ORCHESTRATOR_CAPABILITIES)
            for index in range(6):
                store.add_knowledge_record(record(
                    f"K{index}", KnowledgeRecordType.CLAIM,
                    f"Neuron verified compute observation {index} " + ("x" * 120),
                    {"fixture": "limits"},
                ))
            limits = ContextLimits(
                max_search_terms=2, max_matching_records=2, max_dependencies=1,
                max_contradictions=1, max_failures=1, max_serialized_characters=850,
            )
            packet = ContextCompiler(store, limits).compile(TASK)
            self.assertLessEqual(len(packet.matching_records), 2)
            self.assertLessEqual(len(packet.direct_dependencies), 1)
            self.assertLessEqual(len(packet.direct_contradictions), 1)
            self.assertLessEqual(len(packet.relevant_failures), 1)
            self.assertLessEqual(packet.serialized_character_count, 850)
            store.close()


def record(stable_id: str, record_type: KnowledgeRecordType, statement: str,
           provenance: dict[str, str]) -> KnowledgeRecord:
    return KnowledgeRecord(
        stable_id=stable_id, record_type=record_type,
        epistemic_status=(
            EpistemicStatus.HYPOTHESIS
            if record_type is KnowledgeRecordType.HYPOTHESIS
            else EpistemicStatus.UNKNOWN
            if record_type is KnowledgeRecordType.QUESTION
            else EpistemicStatus.CLAIMED
        ),
        verification_state=VerificationState.CANDIDATE,
        statement=statement, provenance=provenance,
        source_refs=["discussion:3dprint-additive-economics"],
    )


def link(stable_id: str, source: str, target: str,
         relationship_type: KnowledgeRelationshipType,
         provenance: dict[str, str]) -> KnowledgeRelationship:
    return KnowledgeRelationship(
        stable_id=stable_id, source_record_id=source, target_record_id=target,
        relationship_type=relationship_type, provenance=provenance,
    )


if __name__ == "__main__":
    unittest.main()
