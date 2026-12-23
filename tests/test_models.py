import unittest
from decimal import Decimal

from pydantic import ValidationError

from neuron_workbench.models import (
    AuditOutput,
    AuditResult,
    AuditStatus,
    Claim,
    EpistemicStatus,
    Evidence,
    DataOrigin,
    ImprovementDirection,
    KnowledgeRecord,
    KnowledgeRecordType,
    KnowledgeRelationship,
    KnowledgeRelationshipType,
    MeasurementObservation,
    MeasurementTimeWindow,
    MeasurementTransformation,
    MetricDefinition,
    MetricScaleType,
    TransformationInput,
    TransformationKind,
    TransformationOperation,
    ValueBasis,
    ProvisionalFinding,
    Provenance,
    ResearchOutput,
    Source,
    VerificationState,
    ratio,
    relative_change_percent,
    DiscoveryObjectType,
)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.source = Source(
            source_id="S001",
            title="Example",
            content="A source",
            provenance=Provenance(content_hash="abc"),
        )
        self.research = ResearchOutput(
            evidence=[Evidence(evidence_id="E001", source_id="S001", quotation="A source")],
            claims=[Claim(
                claim_id="C001",
                statement="Example claim",
                source_ids=["S001"],
                evidence_ids=["E001"],
                confidence=0.8,
            )],
        )

    def test_claim_and_audit_links(self):
        self.research.validate_links([self.source])
        audit = AuditOutput(results=[AuditResult(
            claim_id="C001", status=AuditStatus.PASS, rationale="Directly supported."
        )])
        audit.validate_links(self.research)

    def test_missing_audit_is_rejected(self):
        with self.assertRaises(ValueError):
            AuditOutput(results=[]).validate_links(self.research)

    def test_unknown_audit_claim_is_rejected(self):
        audit = AuditOutput(results=[AuditResult(
            claim_id="C999", status=AuditStatus.PASS, rationale="Not a real claim."
        )])
        with self.assertRaises(ValueError):
            audit.validate_links(self.research)

    def test_only_pass_is_memory_eligible(self):
        passed = ProvisionalFinding(
            claim=self.research.claims[0],
            audit=AuditResult(claim_id="C001", status=AuditStatus.PASS, rationale="Supported"),
        )
        uncertain = ProvisionalFinding(
            claim=self.research.claims[0],
            audit=AuditResult(claim_id="C001", status=AuditStatus.UNCERTAIN, rationale="Weak"),
        )
        self.assertTrue(passed.eligible_for_memory)
        self.assertFalse(uncertain.eligible_for_memory)

    def test_accepted_knowledge_requires_verification_and_support(self):
        base = {
            "stable_id": "K001", "record_type": KnowledgeRecordType.CLAIM,
            "epistemic_status": EpistemicStatus.CLAIMED,
            "verification_state": VerificationState.ACCEPTED,
            "statement": "A durable claim", "provenance": {"method": "test"},
        }
        with self.assertRaises(ValidationError):
            KnowledgeRecord.model_validate(base)
        with self.assertRaises(ValidationError):
            KnowledgeRecord.model_validate({**base, "verification_ref": "AUDIT-1"})
        record = KnowledgeRecord.model_validate({
            **base, "verification_ref": "AUDIT-1", "evidence_refs": ["E001"]
        })
        self.assertEqual(record.verification_state, VerificationState.ACCEPTED)

    def test_failed_or_uncertain_knowledge_preserves_reason(self):
        for state in (VerificationState.FAILED, VerificationState.UNCERTAIN):
            with self.assertRaises(ValidationError):
                KnowledgeRecord(
                    stable_id=f"K-{state.value}", record_type=KnowledgeRecordType.FAILURE,
                    epistemic_status=EpistemicStatus.REJECTED, verification_state=state,
                    statement="A failed assertion", producing_run_id="RUN-1",
                )

    def test_relationship_requires_audit_provenance(self):
        with self.assertRaises(ValidationError):
            KnowledgeRelationship(
                stable_id="R001", source_record_id="K001", target_record_id="K002",
                relationship_type=KnowledgeRelationshipType.SUPPORTS,
            )

    def test_measurement_origin_and_basis_rules(self):
        base = {
            "stable_id": "O001", "metric_definition_id": "M001",
            "knowledge_record_id": "K001", "value": Decimal("1"),
            "value_basis": ValueBasis.ESTIMATED,
            "transformation_kind": TransformationKind.DIRECT,
            "data_origin": DataOrigin.SYNTHETIC,
        }
        with self.assertRaises(ValidationError):
            MeasurementObservation(**base, method="illustrative fixture")
        with self.assertRaises(ValidationError):
            MeasurementObservation(
                **{**base, "value_basis": ValueBasis.MEASURED},
                source_refs=["S001"], method="protocol-v1",
            )
        with self.assertRaises(ValidationError):
            MeasurementObservation(**base, source_refs=["S001"])
        observation = MeasurementObservation(
            **base, source_refs=["S001"], assumptions=["illustrative only"]
        )
        self.assertEqual(observation.value_basis, ValueBasis.ESTIMATED)

    def test_measurement_metadata_rejects_whitespace_only_values(self):
        base = {
            "stable_id": "O-WHITESPACE", "metric_definition_id": "M001",
            "knowledge_record_id": "K001", "value": Decimal("1"),
            "transformation_kind": TransformationKind.DIRECT,
            "data_origin": DataOrigin.EMPIRICAL, "source_refs": ["S001"],
        }
        for method in (" ", "\t"):
            with self.subTest(method=repr(method)), self.assertRaises(ValidationError):
                MeasurementObservation(
                    **base, value_basis=ValueBasis.MEASURED, method=method,
                )
        with self.assertRaises(ValidationError):
            MeasurementObservation(
                **base, value_basis=ValueBasis.ESTIMATED, assumptions=[" "],
            )
        observation = MeasurementObservation(
            **base, value_basis=ValueBasis.ESTIMATED,
            assumptions=[" ", "  fixed   sampling protocol  ", "\t"],
        )
        self.assertEqual(observation.assumptions, ["fixed sampling protocol"])

    def test_measurement_metadata_rejects_invisible_format_only_values(self):
        base = {
            "stable_id": "O-INVISIBLE", "metric_definition_id": "M001",
            "knowledge_record_id": "K001", "value": Decimal("1"),
            "transformation_kind": TransformationKind.DIRECT,
            "data_origin": DataOrigin.EMPIRICAL, "source_refs": ["S001"],
        }
        invisible_methods = (
            "\u200b", "\ufe0f", "\ufe0e", " \t\ufe0f\n ",
            "\u200b\ufe0e", " \u200b\ufe0f\t",
        )
        for method in invisible_methods:
            with self.subTest(method=repr(method)), self.assertRaises(ValidationError):
                MeasurementObservation(
                    **base, value_basis=ValueBasis.MEASURED, method=method,
                )
        with self.assertRaises(ValidationError):
            MeasurementObservation(
                **base, value_basis=ValueBasis.ESTIMATED,
                assumptions=[" ", "\u200b", "\ufe0e", " \u200b\ufe0f\t"],
            )
        observation = MeasurementObservation(
            **base, value_basis=ValueBasis.ESTIMATED,
            method=" \u200b  Visible\ufe0f   Prótocöl \u200b\t",
            assumptions=["\u200b\ufe0e", "  fixed \u200b  sampling\ufe0f  "],
        )
        self.assertEqual(observation.method, "Visible Prótocöl")
        self.assertEqual(observation.assumptions, ["fixed sampling"])

    def test_time_windows_and_lineage_inputs_are_strict(self):
        with self.assertRaises(ValidationError):
            MeasurementTimeWindow(utc_start="2026-09-08T00:00:00Z")
        with self.assertRaises(ValidationError):
            MeasurementTransformation(
                output_observation_id="O002", operation=TransformationOperation.RATIO,
                formula="a / b", method="decimal arithmetic", method_version="1",
                provenance={"test": True},
                inputs=[
                    TransformationInput(input_observation_id="O001", role="numerator", order=1),
                    TransformationInput(input_observation_id="O001", role="denominator", order=2),
                ],
            )
        with self.assertRaises(ValidationError):
            MeasurementTransformation(
                output_observation_id="O002", operation=TransformationOperation.RATIO,
                formula="a / b", method="decimal arithmetic", method_version="1",
                provenance={"test": True},
                inputs=[TransformationInput(
                    input_observation_id="O002", role="numerator", order=1
                )],
            )

    def test_decimal_calculations_reject_zero_divisors(self):
        self.assertEqual(relative_change_percent(Decimal("100"), Decimal("105")), Decimal("5"))
        self.assertEqual(ratio(Decimal("10"), Decimal("5")), Decimal("2"))
        with self.assertRaises(ZeroDivisionError):
            relative_change_percent(Decimal("0"), Decimal("1"))
        with self.assertRaises(ZeroDivisionError):
            ratio(Decimal("1"), Decimal("0"))

    def test_discovery_object_type_values(self):
        self.assertEqual([x.value for x in DiscoveryObjectType], [
            "OBSERVATION",
            "DERIVED_RESULT",
            "RESIDUAL",
            "CANDIDATE_MECHANISM",
            "REGISTERED_PREDICTION",
            "TEST",
        ])


if __name__ == "__main__":
    unittest.main()
