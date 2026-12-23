from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..capabilities import CapabilitySet
from ..models import Capability


class SourceCache:
    def __init__(self, root: Path, capabilities: CapabilitySet):
        capabilities.require(Capability.WRITE_RUN_ARTIFACT)
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def content_hash(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def put(self, content: str, metadata: dict[str, Any]) -> tuple[str, bool]:
        digest = self.content_hash(content)
        path = self.root / f"{digest}.json"
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing.get("content_hash") != digest or existing.get("content") != content:
                raise ValueError(f"source cache integrity check failed for {digest}")
            return digest, True
        normalized_metadata = dict(metadata)
        normalized_metadata["content_hash"] = digest
        payload = {"content_hash": digest, "content": content, "metadata": normalized_metadata}
        # Written whole or not at all: a write cut off part-way must not leave a truncated
        # file that every later read of this paper fails on.
        temporary = self.root / f"{digest}.{uuid4().hex}.tmp"
        try:
            with temporary.open("x", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
                handle.write("\n")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return digest, False
