"""Payload-scoped human acceptance for the app's finding promotion API.

This is an application boundary, not authentication or protection against a host
process editing Python/SQLite. Model outputs cannot supply an approval. A human
must inspect the exact proposal and attest the locally controlled model identities.
Old runs are never repaired or silently grandfathered into this policy.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .models import AuditOutput, AuditStatus, EscalationReason, MemoryRecord, ProvisionalFinding, ResearchOutput, Source
from .quote_check import check_quotes

POLICY = "app-human-acceptance-v1"
FILES = ("task.json", "sources.json", "evidence.json", "claims.json", "audit.json", "run.json", "events.jsonl")
_SEAL = object()


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def payload_hash(finding: ProvisionalFinding, record: MemoryRecord) -> str:
    return digest({"finding": finding.model_dump(mode="json"), "record": record.model_dump(mode="json")})


def inspect_run(run_path: Path, finding: ProvisionalFinding, record: MemoryRecord) -> dict:
    """Recheck original artifacts and call association; raise on any missing evidence."""
    run_path = run_path.resolve()
    if run_path.name != record.source_run_id:
        raise ValueError("run directory does not match the proposal")
    hashes, saved = {}, {}
    for name in FILES:
        raw = (run_path / name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        if name != "events.jsonl":
            saved[name] = json.loads(raw.decode("utf-8-sig"))
    run = saved["run.json"]
    if run.get("run_id") != record.source_run_id or run.get("status") != "COMPLETED":
        raise ValueError("only a completed matching run can be reviewed")
    # Per finding (owner's decision, 2026-10-07): only an escalation of THIS claim blocks it; a
    # sibling claim that failed or escalated does not make a passed, quote-checked one wrong.
    # An escalation that names no claim still blocks every finding of the run.
    escalation = run.get("escalation") or {}
    named = escalation.get("claim_ids") or []
    if (escalation.get("requested") and (not named or record.source_claim_id in named)) or run.get("error"):
        raise ValueError("unresolved escalation of this claim prevents acceptance")
    if run.get("task") != saved["task.json"] or record.project != saved["task.json"].get("project"):
        raise ValueError("task/project mismatch")
    sources = [Source.model_validate(item) for item in saved["sources.json"]]
    for source in sources:
        if hashlib.sha256(source.content.encode("utf-8")).hexdigest() != source.provenance.content_hash:
            raise ValueError("source hash mismatch")
    research = ResearchOutput.model_validate({"claims": saved["claims.json"], "evidence": saved["evidence.json"]})
    audit = AuditOutput.model_validate(saved["audit.json"])
    research.validate_links(sources)
    audit.validate_links(research)
    checked, misses = check_quotes(research, sources, audit)
    mine = next((r for r in checked.results if r.claim_id == record.source_claim_id), None)
    if (mine is None or mine.status is not AuditStatus.PASS or mine.escalation_reasons
            or any(claim_id == record.source_claim_id for claim_id, _ in misses)):
        raise ValueError("this claim needs a verifier PASS, real quotes and no escalation")
    # Contradictions are investigated, not approved past (owner, 2026-10-07): a sibling claim with
    # conflicting evidence holds this finding until the owner resolves the pair in review (accept()).
    contradicted = sorted(r.claim_id for r in checked.results if r.claim_id != record.source_claim_id
                          and (r.contradictory_evidence_ids
                               or EscalationReason.CONFLICTING_EVIDENCE in r.escalation_reasons))
    claim = next((c for c in research.claims if c.claim_id == record.source_claim_id), None)
    result = next((r for r in audit.results if r.claim_id == record.source_claim_id), None)
    if claim != finding.claim or result != finding.audit:
        raise ValueError("proposal differs from the reviewed run")
    expected_provenance = {s.source_id: s.provenance.model_dump(mode="json")
                           for s in sources if s.source_id in claim.source_ids}
    if (record.statement != claim.statement or record.why != result.rationale
            or record.confidence != claim.confidence or record.provenance != expected_provenance):
        raise ValueError("memory payload differs from the reviewed claim")
    events = [json.loads(line) for line in (run_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    requests = [e for e in events if e.get("event") == "MODEL_REQUEST"]
    usages = [e for e in events if e.get("event") == "MODEL_USAGE"]
    responses = [e for e in events if e.get("event") == "MODEL_RESPONSE"]
    if ([e.get("role") for e in requests] != ["researcher", "verifier"]
            or len(usages) != 2 or len(responses) != 2):
        raise ValueError("acceptance requires exactly one researcher then one verifier call")
    ids = [e.get("call_id") for e in requests]
    if not all(isinstance(i, str) and i.strip() for i in ids) or len(set(ids)) != 2:
        raise ValueError("model calls require distinct identities")
    identities = {}
    for request in requests:
        role, call_id = request["role"], request["call_id"]
        usage = [e for e in usages if e.get("role") == role and e.get("call_id") == call_id]
        response = [e for e in responses if e.get("role") == role and e.get("call_id") == call_id]
        if len(usage) != 1 or len(response) != 1:
            raise ValueError("call telemetry/response mismatch")
        usage = usage[0]
        counts = [usage.get(k) for k in ("input_tokens", "output_tokens", "total_tokens")]
        if (any(type(c) is not int or c <= 0 for c in counts) or counts[0] + counts[1] != counts[2]
                or usage.get("total_tokens_basis") != "reported" or usage.get("status") != "COMPLETED"):
            raise ValueError("complete positive backend-reported token metrics are required")
        identity = usage.get("model_identity") or {}
        weight = identity.get("digest", "")
        family = identity.get("family", "")
        if (not isinstance(weight, str) or len(weight) != 64 or any(c not in "0123456789abcdef" for c in weight)
                or not isinstance(family, str) or not family.strip()
                or identity.get("model") != request.get("model")):
            raise ValueError("recorded model weight digest and family are required; names alone are insufficient")
        identities[role] = identity
    if (identities["researcher"]["digest"] == identities["verifier"]["digest"]
            or identities["researcher"]["family"].casefold() == identities["verifier"]["family"].casefold()):
        raise ValueError("this acceptance path requires distinct weights and model families")
    if any(e.get("event") in {"MEMORY_PROMOTED", "RETRY", "ERROR"} for e in events):
        raise ValueError("preexisting promotion, retry or error prevents baseline acceptance")
    for request in requests:
        usage = next(e for e in usages if e["call_id"] == request["call_id"])
        response = next(e for e in responses if e["call_id"] == request["call_id"])
        if not events.index(request) < events.index(usage) < events.index(response):
            raise ValueError("call event ordering is invalid")
    if events.index(responses[0]) >= events.index(requests[1]):
        raise ValueError("verifier must follow the completed researcher")
    return {"artifact_hashes": hashes, "model_identities": identities, "run_path": str(run_path),
            "contradicted_siblings": contradicted}


@dataclass(frozen=True, init=False)
class PromotionApproval:
    run_path: Path
    _seal: object = field(repr=False, compare=False)
    _issued_document_hash: str = field(repr=False, compare=False)
    _document_json: str = field(init=False, repr=False)

    def __init__(self, document: dict, run_path: Path, _seal: object,
                 _issued_document_hash: str = ""):
        object.__setattr__(self, "run_path", run_path)
        object.__setattr__(self, "_seal", _seal)
        object.__setattr__(self, "_issued_document_hash", _issued_document_hash)
        object.__setattr__(self, "_document_json", json.dumps(
            document, ensure_ascii=False, sort_keys=True, separators=(",", ":")))

    @property
    def document(self) -> dict:
        """Return a detached JSON-compatible copy of the immutable issued content."""
        return json.loads(self._document_json)

    def validate(self, finding: ProvisionalFinding, record: MemoryRecord, destination: Path) -> None:
        if self._seal is not _SEAL:
            raise ValueError("approval must be issued by the human acceptance service")
        if hashlib.sha256(self._document_json.encode()).hexdigest() != self._issued_document_hash:
            raise ValueError("issued acceptance document changed; repeat human review")
        document = self.document
        if document.get("policy") != POLICY:
            raise ValueError("approval must be issued by the human acceptance service")
        if (document["payload_hash"] != payload_hash(finding, record)
                or document["destination"] != str(destination.resolve())):
            raise ValueError("approval is scoped to a different payload or destination")
        if inspect_run(self.run_path, finding, record) != document["inspection"]:
            raise ValueError("reviewed artifacts changed; repeat human review")


def accept(finding: ProvisionalFinding, record: MemoryRecord, run_path: Path, destination: Path, *,
           reviewer: str, criterion: str, identity_evidence: str,
           contradiction_resolution: str = "") -> PromotionApproval:
    """Trusted UI/CLI call after a human reviews this exact payload and destination.

    contradiction_resolution: when another claim from the same paper has conflicting evidence,
    the owner's note on how they resolved the pair after seeing both side by side; required then.

    identity_evidence records the human's checked protected installation/runtime
    source. /api/tags alone is a server assertion, not cryptographic attestation.
    """
    if not all(isinstance(v, str) and v.strip() for v in (reviewer, criterion, identity_evidence)):
        raise ValueError("human reviewer, evidence criterion and identity evidence are required")
    inspection = inspect_run(run_path, finding, record)
    if inspection["contradicted_siblings"] and not (isinstance(contradiction_resolution, str)
                                                    and contradiction_resolution.strip()):
        raise ValueError("held: claims " + ", ".join(inspection["contradicted_siblings"]) + " from this paper "
                         "have conflicting evidence; resolve the contradiction in review first")
    document = {"policy": POLICY, "payload_hash": payload_hash(finding, record),
                "destination": str(destination.resolve()), "inspection": inspection,
                "reviewer": reviewer.strip(), "criterion": criterion.strip(),
                "identity_evidence": identity_evidence.strip(),
                "contradiction_resolution": contradiction_resolution.strip() if inspection["contradicted_siblings"] else "",
                "accepted_at": datetime.now(timezone.utc).isoformat()}
    return PromotionApproval(document, run_path.resolve(), _SEAL, digest(document))
