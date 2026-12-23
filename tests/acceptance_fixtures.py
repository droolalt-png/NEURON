"""Complete disposable artifacts for testing the real human acceptance boundary."""
import hashlib
import json
from pathlib import Path

from neuron_workbench.acceptance import accept
from neuron_workbench.models import ResearchTask, ResearchRun, Source, utc_now, MemoryRecord, ProvisionalFinding


def fixture_approval(finding, record, runs: Path, destination: Path):
    folder = runs / record.source_run_id
    folder.mkdir(parents=True, exist_ok=True)
    sources = [Source(source_id=key, title="Fixture", content=finding.claim.statement,
                      provenance=record.provenance[key]) for key in finding.claim.source_ids]
    task = ResearchTask(task_id="TASK-fixture", question="What does the fixture report?", project=record.project)
    run = ResearchRun(run_id=record.source_run_id, task=task, status="COMPLETED", started_at=utc_now())
    documents = {"task.json": task.model_dump(mode="json"), "run.json": run.model_dump(mode="json"),
                 "sources.json": [s.model_dump(mode="json") for s in sources],
                 "claims.json": [finding.claim.model_dump(mode="json")],
                 "evidence.json": [{"evidence_id": finding.claim.evidence_ids[0],
                                    "source_id": finding.claim.source_ids[0], "quotation": finding.claim.statement}],
                 "audit.json": {"results": [finding.audit.model_dump(mode="json")]}}
    for name, document in documents.items():
        (folder / name).write_text(json.dumps(document), encoding="utf-8")
    events = []
    for role, model, family in (("researcher", "qwen", "qwen"), ("verifier", "llama", "llama")):
        events.extend([{"event": "MODEL_REQUEST", "role": role, "call_id": role, "model": model},
                       {"event": "MODEL_USAGE", "role": role, "call_id": role,
                        "input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
                        "total_tokens_basis": "reported", "status": "COMPLETED",
                        "model_identity": {"model": model, "digest": hashlib.sha256(model.encode()).hexdigest(),
                                           "family": family, "source": "disposable fixture identity"}},
                       {"event": "MODEL_RESPONSE", "role": role, "call_id": role}])
    (folder / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return accept(finding, record, folder, destination, reviewer="fixture owner",
                  criterion="fixture statement is exactly quoted", identity_evidence="fixture-only identities")


def seed_legacy_memory(store, finding, record):
    """Populate historical rows without pretending fixture seeding is new claim acceptance."""
    values = record.model_dump(mode="json")
    values["provenance_json"] = json.dumps(values.pop("provenance"))
    columns = list(values)
    with store.connection:
        store.connection.execute(f"INSERT INTO memory ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
                                 [values[key] for key in columns])


def seed_legacy_approval(queue, memory_id, destination):
    """Historical owner-reviewed fixtures for recall/audit, not a runtime acceptance bypass."""
    from neuron_workbench.pending import APPROVAL_CAPABILITIES
    from neuron_workbench.storage.memory import MemoryStore
    row = queue._pending_row(memory_id)
    f = ProvisionalFinding.model_validate_json(row["finding_json"])
    r = MemoryRecord.model_validate_json(row["record_json"])
    store = MemoryStore(destination, APPROVAL_CAPABILITIES)
    try:
        seed_legacy_memory(store, f, r)
    finally:
        store.close()
    queue._decide(memory_id, "APPROVED", "historical fixture owner")
