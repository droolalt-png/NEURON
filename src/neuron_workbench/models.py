from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from enum import StrEnum
from typing import Any
import hashlib
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


_DEFAULT_IGNORABLE_RANGES = (
    (0x034F, 0x034F), (0x115F, 0x1160), (0x17B4, 0x17B5),
    (0x180B, 0x180F), (0x200B, 0x200F), (0x202A, 0x202E),
    (0x2060, 0x206F), (0x3164, 0x3164), (0xFE00, 0xFE0F),
    (0xFEFF, 0xFEFF), (0xFFA0, 0xFFA0), (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A), (0xE0000, 0xE0FFF),
)


def _is_default_ignorable(character: str) -> bool:
    code_point = ord(character)
    return unicodedata.category(character) == "Cf" or any(
        start <= code_point <= end for start, end in _DEFAULT_IGNORABLE_RANGES
    )


def canonical_metadata_text(value: str) -> str:
    visible = "".join(character for character in value if not _is_default_ignorable(character))
    return " ".join(visible.split())


def _visible(value: str | None) -> bool:
    return value is not None and any(
        character.isprintable() and not character.isspace()
        for character in canonical_metadata_text(value)
    )


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Capability(StrEnum):
    READ_SOURCE = "READ_SOURCE"
    WRITE_RUN_ARTIFACT = "WRITE_RUN_ARTIFACT"
    WRITE_MEMORY = "WRITE_MEMORY"
    REQUEST_EXECUTION = "REQUEST_EXECUTION"


class EscalationReason(StrEnum):
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"
    VERIFIER_UNCERTAIN = "VERIFIER_UNCERTAIN"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    HIGH_IMPACT_CLAIM = "HIGH_IMPACT_CLAIM"
    TOOL_FAILURE = "TOOL_FAILURE"


class AuditStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNCERTAIN = "UNCERTAIN"


class MemoryType(StrEnum):
    DECISION = "DECISION"
    FINDING = "FINDING"
    CONTRADICTION = "CONTRADICTION"
    QUESTION = "QUESTION"
    FAILURE = "FAILURE"
    TRANSIENT = "TRANSIENT"


class KnowledgeRecordType(StrEnum):
    CLAIM = "CLAIM"
    HYPOTHESIS = "HYPOTHESIS"
    QUESTION = "QUESTION"
    FAILURE = "FAILURE"


class EpistemicStatus(StrEnum):
    OBSERVED = "OBSERVED"
    CLAIMED = "CLAIMED"
    DERIVED = "DERIVED"
    INFERRED = "INFERRED"
    HYPOTHESIS = "HYPOTHESIS"
    UNKNOWN = "UNKNOWN"
    REJECTED = "REJECTED"


class VerificationState(StrEnum):
    CANDIDATE = "CANDIDATE"
    ACCEPTED = "ACCEPTED"
    FAILED = "FAILED"
    UNCERTAIN = "UNCERTAIN"


class KnowledgeRelationshipType(StrEnum):
    SUPPORTS = "SUPPORTS"
    CONTRADICTS = "CONTRADICTS"
    SUPERSEDES = "SUPERSEDES"
    DEPENDS_ON = "DEPENDS_ON"
    REFINES = "REFINES"
    INVALIDATES = "INVALIDATES"


class ResidualType(StrEnum):
    UNSUPPORTED_PORTION = "UNSUPPORTED_PORTION"
    CONTRADICTION = "CONTRADICTION"
    MISSING_EVIDENCE = "MISSING_EVIDENCE"
    UNCERTAINTY = "UNCERTAINTY"
    FAILED_ASSUMPTION = "FAILED_ASSUMPTION"
    UNRESOLVED_DEPENDENCY = "UNRESOLVED_DEPENDENCY"
    VERIFICATION_DEFECT = "VERIFICATION_DEFECT"


class ValueBasis(StrEnum):
    MEASURED = "MEASURED"
    ESTIMATED = "ESTIMATED"
    INFERRED = "INFERRED"
    PROJECTED = "PROJECTED"


class TransformationKind(StrEnum):
    DIRECT = "DIRECT"
    CALCULATED = "CALCULATED"
    DERIVED = "DERIVED"


class DataOrigin(StrEnum):
    EMPIRICAL = "EMPIRICAL"
    DOCUMENTARY = "DOCUMENTARY"
    SYNTHETIC = "SYNTHETIC"


class MetricScaleType(StrEnum):
    RATIO = "RATIO"
    INTERVAL = "INTERVAL"
    ORDINAL = "ORDINAL"


class ImprovementDirection(StrEnum):
    HIGHER_IS_BETTER = "HIGHER_IS_BETTER"
    LOWER_IS_BETTER = "LOWER_IS_BETTER"
    CONTEXT_DEPENDENT = "CONTEXT_DEPENDENT"


class TransformationOperation(StrEnum):
    RELATIVE_CHANGE_PERCENT = "RELATIVE_CHANGE_PERCENT"
    PERCENTAGE_POINT_CHANGE = "PERCENTAGE_POINT_CHANGE"
    RATIO = "RATIO"


class StructuredEvidenceKind(StrEnum):
    TABLE_CELL = "TABLE_CELL"


class CellValueStatus(StrEnum):
    PRESENT = "PRESENT"
    BLANK = "BLANK"
    REPORTED_MISSING = "REPORTED_MISSING"


class DiscoveryObjectType(StrEnum):
    OBSERVATION = "OBSERVATION"
    DERIVED_RESULT = "DERIVED_RESULT"
    RESIDUAL = "RESIDUAL"
    CANDIDATE_MECHANISM = "CANDIDATE_MECHANISM"
    REGISTERED_PREDICTION = "REGISTERED_PREDICTION"
    TEST = "TEST"


class DiscoveryObject(StrictModel):
    stable_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    object_type: DiscoveryObjectType
    statement: str = Field(min_length=1)
    source_refs: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    producing_run_id: str | None = None

    @model_validator(mode="after")
    def linked_to_origin(self) -> "DiscoveryObject":
        if not (self.source_refs or self.evidence_refs or self.producing_run_id):
            raise ValueError("discovery object requires source, evidence, or producing-run reference")
        return self


class Provenance(StrictModel):
    url: str | None = None
    source_title: str | None = None
    retrieved_at: datetime | None = None
    repository_url: str | None = None
    git_commit: str | None = None
    file_path: str | None = None
    line_start: int | None = Field(default=None, ge=1)
    line_end: int | None = Field(default=None, ge=1)
    content_hash: str

    @model_validator(mode="after")
    def valid_lines(self) -> "Provenance":
        if self.line_end is not None and self.line_start is None:
            raise ValueError("line_end requires line_start")
        if self.line_end is not None and self.line_end < self.line_start:
            raise ValueError("line_end must be >= line_start")
        return self


class ResearchTask(StrictModel):
    task_id: str
    question: str = Field(min_length=1)
    project: str = "default"
    created_at: datetime = Field(default_factory=utc_now)


class Source(StrictModel):
    source_id: str
    title: str
    content: str = Field(min_length=1)
    provenance: Provenance
    cache_hit: bool = False


class Evidence(StrictModel):
    evidence_id: str
    source_id: str
    quotation: str = Field(min_length=1)
    context: str | None = None


class StructuredSource(Source):
    """Recoverable text handoff; its content hash is verified, never assumed."""

    source_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")

    @model_validator(mode="after")
    def verified_content_identity(self) -> "StructuredSource":
        digest = hashlib.sha256(self.content.encode("utf-8")).hexdigest()
        if self.provenance.content_hash != digest:
            raise ValueError("structured source content hash does not match UTF-8 content")
        if not _visible(self.title):
            raise ValueError("structured source title must be visible")
        for item in (self.provenance.url, self.provenance.file_path,
                     self.provenance.source_title, self.provenance.repository_url):
            if item is not None and not _visible(item):
                raise ValueError("source provenance text must be visible when supplied")
        return self


class StructuredEvidenceLocation(StrictModel):
    page_number: int | None = Field(default=None, ge=1, strict=True)
    section_path: list[str] = Field(default_factory=list)
    locator: str | None = None

    @model_validator(mode="after")
    def identifiable_location(self) -> "StructuredEvidenceLocation":
        if not (self.page_number is not None or self.section_path or _visible(self.locator)):
            raise ValueError("structured evidence requires a page, section path, or locator")
        if any(not _visible(item) for item in self.section_path):
            raise ValueError("structured evidence section path entries must be visible")
        if self.locator is not None and not _visible(self.locator):
            raise ValueError("locator must be visible when present")
        return self


class TableHeader(StrictModel):
    stable_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    text: str
    start_index: int = Field(ge=0, strict=True)
    is_group: bool = Field(default=False, strict=True)
    span: int | None = Field(default=None, ge=2, strict=True)
    qualifier: str | None = None

    @model_validator(mode="after")
    def visible_source_text(self) -> "TableHeader":
        if not _visible(self.text):
            raise ValueError("table header text must be visible")
        if self.qualifier is not None and not _visible(self.qualifier):
            raise ValueError("table header qualifier must be visible when present")
        if self.is_group != (self.span is not None):
            raise ValueError("group headers require a span; leaf headers cannot span")
        return self


class StructuredEvidence(StrictModel):
    evidence_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    source_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    source_content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    evidence_kind: StructuredEvidenceKind
    source_location: StructuredEvidenceLocation
    table_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    table_caption: str | None = None
    row_index: int = Field(ge=0, strict=True)
    column_index: int = Field(ge=0, strict=True)
    row_header_path: list[TableHeader]
    column_header_path: list[TableHeader]
    cell_value: str
    value_status: CellValueStatus = CellValueStatus.PRESENT
    units: str | None = None
    footnotes: list[str] = Field(default_factory=list)
    qualifiers: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def explicit_table_relationships(self) -> "StructuredEvidence":
        if not _visible(self.table_id):
            raise ValueError("structured table evidence requires a visible table identity")
        if self.table_caption is not None and not _visible(self.table_caption):
            raise ValueError("table caption must be visible when present")
        for path_name, path, index in (
            ("row", self.row_header_path, self.row_index),
            ("column", self.column_header_path, self.column_index),
        ):
            identifiers = [header.stable_id for header in path]
            if len(identifiers) != len(set(identifiers)):
                raise ValueError(f"{path_name} header path identifiers must be unique")
            previous = None
            for header in path:
                end = header.start_index + (header.span or 1)
                if not header.start_index <= index < end:
                    raise ValueError(f"{path_name} header does not cover the cell position")
                if previous is not None and (
                    not previous.is_group or header.start_index < previous.start_index
                    or end > previous.start_index + previous.span
                ):
                    raise ValueError(f"{path_name} header hierarchy is not nested")
                previous = header
        if self.units is not None and not _visible(self.units):
            raise ValueError("units must be visible when present; None means unknown")
        if self.value_status is CellValueStatus.BLANK:
            if self.cell_value.strip():
                raise ValueError("blank cells may contain only literal whitespace")
        elif not _visible(self.cell_value):
            raise ValueError("nonblank cells require visible source text")
        if any(not _visible(item) for item in [*self.footnotes, *self.qualifiers]):
            raise ValueError("footnotes and qualifiers must contain visible source text")
        return self


class Claim(StrictModel):
    claim_id: str
    statement: str = Field(min_length=1)
    source_ids: list[str] = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    high_impact: bool = False

    @field_validator("statement")
    @classmethod
    def visible_statement(cls, value: str) -> str:
        if not _visible(value):   # a whitespace-only claim must not reach the verifier or the queue
            raise ValueError("claim statement must contain visible text")
        return value

    @field_validator("confidence", mode="before")
    @classmethod
    def numeric_confidence(cls, value: Any) -> Any:
        if isinstance(value, bool):   # "confidence": true is not 1.0
            raise ValueError("confidence must be a number from 0.0 to 1.0, not true/false")
        return value


class ResearchOutput(StrictModel):
    evidence: list[Evidence]
    claims: list[Claim]

    def validate_links(self, sources: list[Source]) -> None:
        source_ids = {item.source_id for item in sources}
        evidence_by_id = {item.evidence_id: item for item in self.evidence}
        if len(evidence_by_id) != len(self.evidence):
            raise ValueError("duplicate evidence_id")
        claim_ids = {item.claim_id for item in self.claims}
        if len(claim_ids) != len(self.claims):
            raise ValueError("duplicate claim_id")
        for evidence in self.evidence:
            if evidence.source_id not in source_ids:
                raise ValueError(f"unknown source_id: {evidence.source_id}")
        for claim in self.claims:
            if not set(claim.source_ids) <= source_ids:
                raise ValueError(f"claim {claim.claim_id} references an unknown source")
            if not set(claim.evidence_ids) <= evidence_by_id.keys():
                raise ValueError(f"claim {claim.claim_id} references unknown evidence")
            for evidence_id in claim.evidence_ids:
                if evidence_by_id[evidence_id].source_id not in claim.source_ids:
                    raise ValueError(f"claim {claim.claim_id} evidence/source mismatch")


class AuditResult(StrictModel):
    claim_id: str
    status: AuditStatus
    rationale: str = Field(min_length=1)
    contradictory_evidence_ids: list[str] = Field(default_factory=list)
    # The cap goes to the model only (constrained output): without it a checker can repeat one reason
    # until its output tokens run out and the whole read is lost. Parsing stays as lenient as before.
    escalation_reasons: list[EscalationReason] = Field(
        default_factory=list, json_schema_extra={"maxItems": len(EscalationReason)})


class AuditOutput(StrictModel):
    results: list[AuditResult]

    def validate_links(self, research: ResearchOutput) -> None:
        claim_ids = {item.claim_id for item in research.claims}
        evidence_ids = {item.evidence_id for item in research.evidence}
        result_ids = [item.claim_id for item in self.results]
        if len(result_ids) != len(set(result_ids)):
            raise ValueError("duplicate audit result for claim")
        if set(result_ids) != claim_ids:
            missing = claim_ids - set(result_ids)
            extra = set(result_ids) - claim_ids
            raise ValueError(f"audit coverage mismatch; missing={missing}, extra={extra}")
        for result in self.results:
            if not set(result.contradictory_evidence_ids) <= evidence_ids:
                raise ValueError(f"audit for {result.claim_id} references unknown evidence")


class EscalationRequest(StrictModel):
    requested: bool = False
    reasons: list[EscalationReason] = Field(default_factory=list)
    claim_ids: list[str] = Field(default_factory=list)
    detail: str | None = None

    @model_validator(mode="after")
    def reasons_when_requested(self) -> "EscalationRequest":
        if self.requested and not self.reasons:
            raise ValueError("requested escalation requires at least one reason")
        return self


class ResearchRun(StrictModel):
    run_id: str
    task: ResearchTask
    status: str
    started_at: datetime
    completed_at: datetime | None = None
    escalation: EscalationRequest = Field(default_factory=EscalationRequest)
    error: str | None = None


class MemoryRecord(StrictModel):
    id: str
    type: MemoryType
    statement: str = Field(min_length=1)
    why: str = Field(min_length=1)
    project: str
    source_run_id: str
    source_claim_id: str | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(ge=0.0, le=1.0)
    importance: float = Field(ge=0.0, le=1.0)
    created_at: datetime = Field(default_factory=utc_now)
    last_used_at: datetime | None = None
    decay_policy: str = "standard"


class KnowledgeRecord(StrictModel):
    stable_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    record_type: KnowledgeRecordType
    epistemic_status: EpistemicStatus
    verification_state: VerificationState
    statement: str = Field(min_length=1)
    provenance: dict[str, Any] = Field(default_factory=dict)
    source_refs: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    producing_run_id: str | None = None
    verification_ref: str | None = None
    verification_reason: str | None = None
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def auditable_and_verified(self) -> "KnowledgeRecord":
        if not (self.provenance or self.source_refs or self.evidence_refs or self.producing_run_id):
            raise ValueError("knowledge record requires provenance, a source/evidence reference, or a producing run")
        if self.verification_state is VerificationState.ACCEPTED:
            if not self.verification_ref:
                raise ValueError("accepted knowledge requires a verification reference")
            if not (self.source_refs or self.evidence_refs):
                raise ValueError("accepted knowledge requires supporting source or evidence references")
        if self.verification_state in {VerificationState.FAILED, VerificationState.UNCERTAIN}:
            if not self.verification_reason:
                raise ValueError("failed or uncertain knowledge requires a verification reason")
        return self


class KnowledgeRelationship(StrictModel):
    stable_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    source_record_id: str = Field(min_length=1)
    target_record_id: str = Field(min_length=1)
    relationship_type: KnowledgeRelationshipType
    provenance: dict[str, Any] = Field(default_factory=dict)
    producing_run_id: str | None = None
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def auditable(self) -> "KnowledgeRelationship":
        if not (self.provenance or self.producing_run_id):
            raise ValueError("knowledge relationship requires provenance or a producing run")
        return self


class ResidualRecord(StrictModel):
    stable_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    residual_type: ResidualType
    statement: str = Field(min_length=1)
    knowledge_record_ids: list[str] = Field(default_factory=list)
    source_refs: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    producing_run_id: str | None = None
    verification_ref: str | None = None
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def linked_to_origin(self) -> "ResidualRecord":
        if not (self.knowledge_record_ids or self.source_refs or self.evidence_refs
                or self.producing_run_id or self.verification_ref):
            raise ValueError("residual requires a record, source, evidence, run, or verification reference")
        return self


class MetricDefinition(StrictModel):
    stable_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    metric_name: str = Field(min_length=1)
    display_units: str = Field(min_length=1)
    canonical_units: str = Field(min_length=1)
    scale_type: MetricScaleType
    denominator_meaning: str = Field(min_length=1)
    improvement_direction: ImprovementDirection
    limitations: str = Field(min_length=1)
    provenance: dict[str, Any] = Field(min_length=1)
    created_at: datetime = Field(default_factory=utc_now)


class MeasurementTimeWindow(StrictModel):
    utc_start: datetime | None = None
    utc_end: datetime | None = None

    @model_validator(mode="after")
    def complete_utc_window(self) -> "MeasurementTimeWindow":
        if (self.utc_start is None) != (self.utc_end is None):
            raise ValueError("UTC start and end must both be present or both be absent")
        if self.utc_start is not None:
            if self.utc_start.utcoffset() != timezone.utc.utcoffset(self.utc_start):
                raise ValueError("measurement window start must be UTC")
            if self.utc_end.utcoffset() != timezone.utc.utcoffset(self.utc_end):
                raise ValueError("measurement window end must be UTC")
            if self.utc_end <= self.utc_start:
                raise ValueError("measurement window end must be after start")
        return self


class MeasurementObservation(StrictModel):
    stable_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    metric_definition_id: str = Field(min_length=1)
    knowledge_record_id: str = Field(min_length=1)
    value: Decimal = Field(allow_inf_nan=False)
    value_basis: ValueBasis
    transformation_kind: TransformationKind
    data_origin: DataOrigin
    denominator_value: Decimal | None = Field(default=None, allow_inf_nan=False)
    time_window: MeasurementTimeWindow = Field(default_factory=MeasurementTimeWindow)
    source_refs: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    producing_run_id: str | None = None
    method: str | None = None
    assumptions: list[str] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("method")
    @classmethod
    def meaningful_method(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = canonical_metadata_text(value)
        if not normalized:
            raise ValueError("observation method must not be blank")
        return normalized

    @field_validator("assumptions")
    @classmethod
    def meaningful_assumptions(cls, values: list[str]) -> list[str]:
        return [normalized for item in values if (normalized := canonical_metadata_text(item))]

    @model_validator(mode="after")
    def auditable_origin_and_basis(self) -> "MeasurementObservation":
        if not (self.source_refs or self.evidence_refs or self.producing_run_id):
            raise ValueError("observation requires a source, evidence, or producing-run reference")
        if self.data_origin is DataOrigin.SYNTHETIC and self.value_basis is ValueBasis.MEASURED:
            raise ValueError("synthetic observations cannot be measured")
        if self.value_basis is ValueBasis.MEASURED and not self.method:
            raise ValueError("measured observations require a measurement method or protocol")
        if self.value_basis in {ValueBasis.ESTIMATED, ValueBasis.INFERRED, ValueBasis.PROJECTED}:
            if not (self.method or self.assumptions):
                raise ValueError("estimated, inferred, and projected observations require a method or assumptions")
        return self


class ObservationComparison(StrictModel):
    stable_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    baseline_observation_id: str = Field(min_length=1)
    comparison_observation_id: str = Field(min_length=1)
    provenance: dict[str, Any] = Field(min_length=1)
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def distinct_observations(self) -> "ObservationComparison":
        if self.baseline_observation_id == self.comparison_observation_id:
            raise ValueError("baseline and comparison observations must differ")
        return self


class TransformationInput(StrictModel):
    input_observation_id: str = Field(min_length=1)
    role: str = Field(min_length=1)
    order: int = Field(ge=1)


class MeasurementTransformation(StrictModel):
    output_observation_id: str = Field(min_length=1)
    operation: TransformationOperation
    formula: str = Field(min_length=1)
    method: str = Field(min_length=1)
    method_version: str = Field(min_length=1)
    provenance: dict[str, Any] = Field(min_length=1)
    inputs: list[TransformationInput] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_inputs(self) -> "MeasurementTransformation":
        identifiers = [item.input_observation_id for item in self.inputs]
        positions = [(item.role, item.order) for item in self.inputs]
        if self.output_observation_id in identifiers:
            raise ValueError("measurement transformation cannot reference itself")
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("measurement transformation inputs must be unique")
        if len(positions) != len(set(positions)):
            raise ValueError("measurement transformation role/order positions must be unique")
        return self


def relative_change_percent(baseline: Decimal, comparison: Decimal) -> Decimal:
    if baseline == 0:
        raise ZeroDivisionError("relative change requires a non-zero baseline")
    return ((comparison - baseline) / baseline) * Decimal("100")


def ratio(numerator: Decimal, denominator: Decimal) -> Decimal:
    if denominator == 0:
        raise ZeroDivisionError("ratio requires a non-zero denominator")
    return numerator / denominator


class ProvisionalFinding(StrictModel):
    claim: Claim
    audit: AuditResult

    @property
    def eligible_for_memory(self) -> bool:
        return self.audit.status is AuditStatus.PASS


class ExecutionRequest(StrictModel):
    type: str = "EXECUTE_EXPERIMENT"
    repo: str
    commit: str
    reason: str
    commands: list[str]


def normalize_escalations(research: ResearchOutput, audit: AuditOutput) -> AuditOutput:
    """Add the escalations the app's policy implies (uncertain, low confidence, high impact, conflicting)."""
    claims = {claim.claim_id: claim for claim in research.claims}
    results = []
    for result in audit.results:
        reasons = list(result.escalation_reasons)
        claim = claims[result.claim_id]
        if result.status is AuditStatus.UNCERTAIN and EscalationReason.VERIFIER_UNCERTAIN not in reasons:
            reasons.append(EscalationReason.VERIFIER_UNCERTAIN)
        if claim.confidence < 0.5 and EscalationReason.LOW_CONFIDENCE not in reasons:
            reasons.append(EscalationReason.LOW_CONFIDENCE)
        if claim.high_impact and EscalationReason.HIGH_IMPACT_CLAIM not in reasons:
            reasons.append(EscalationReason.HIGH_IMPACT_CLAIM)
        if result.contradictory_evidence_ids and EscalationReason.CONFLICTING_EVIDENCE not in reasons:
            reasons.append(EscalationReason.CONFLICTING_EVIDENCE)
        results.append(result.model_copy(update={"escalation_reasons": reasons}))
    return AuditOutput(results=results)
