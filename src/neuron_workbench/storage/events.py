from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..capabilities import CapabilitySet
from ..models import Capability


EVENT_FIELDS: dict[str, frozenset[str]] = {
    "RUN_STARTED": frozenset({"run_id", "task_id"}),
    "HARNESS": frozenset({"harness_id"}),
    "TASK_STARTED": frozenset({"role"}),
    "MODEL_REQUEST": frozenset({"provider", "role", "call_id", "model", "api"}),
    "MODEL_RESPONSE": frozenset({"role", "call_id"}),
    "MODEL_USAGE": frozenset({"role", "call_id", "provider_call_id", "input_characters",
                              "schema_characters", "output_characters", "input_tokens",
                              "output_tokens", "total_tokens", "total_tokens_basis",
                              "max_output_tokens", "duration_seconds", "status", "model_identity",
                              "stop_reason", "usage_complete", "usage_gaps",
                              "reasoning_characters"}),
    "SOURCE_FETCH": frozenset({"source_id", "content_hash"}),
    "CACHE_HIT": frozenset({"source_id", "content_hash"}),
    "CLAIM_CREATED": frozenset({"claim_id"}),
    "CLAIM_VERIFIED": frozenset({"claim_id", "status"}),
    "MEMORY_PROMOTED": frozenset({"claim_id", "memory_id"}),
    "FINDING_QUEUED": frozenset({"claim_id", "memory_id"}),
    "QUOTE_CHECK_FAILED": frozenset({"claim_id", "evidence_id"}),
    "MEMORY_CONTEXT": frozenset({"role", "memory_ids", "mode", "eligible", "excluded_same_paper",
                                     "pooled_topics"}),
    "MEMORY_RELATION": frozenset({"claim_id", "memory_id", "relation"}),
    "MEMORY_RELATION_DROPPED": frozenset({"claim_id", "memory_id", "relation"}),
    "RETRY": frozenset({"role", "attempt", "wait_seconds"}),
    "CLAIM_FAILED_UNCHECKED": frozenset({"claim_id", "reason"}),
    "SOURCE_AIMED_AT_AI": frozenset({"source_id", "strong", "weak", "labels"}),
    "CLAIM_HELD_BACK": frozenset({"claim_id", "reason"}),
    "VERIFIER_SKIPPED": frozenset({"reason"}),
    "ESCALATION_REQUESTED": frozenset({"reasons", "claim_ids"}),
    "RUN_COMPLETED": frozenset({"run_id"}),
    "ERROR": frozenset({"error_type"}),
}


class EventLogger:
    def __init__(self, path: Path, capabilities: CapabilitySet):
        capabilities.require(Capability.WRITE_RUN_ARTIFACT)
        self.path = path

    def emit(self, event: str, **data: Any) -> None:
        if event not in EVENT_FIELDS:
            raise ValueError(f"unknown event type: {event}")
        unexpected = set(data) - EVENT_FIELDS[event]
        if unexpected:
            raise ValueError(f"disallowed fields for {event}: {sorted(unexpected)}")
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **data,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
