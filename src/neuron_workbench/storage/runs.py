from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ..capabilities import CapabilitySet
from ..models import Capability
from .events import EventLogger


class RunStore:
    def __init__(self, root: Path, run_id: str, capabilities: CapabilitySet):
        capabilities.require(Capability.WRITE_RUN_ARTIFACT)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id) or run_id in {".", ".."}:
            raise ValueError("run_id must be a simple path-safe identifier")
        self.path = root / run_id
        self.path.mkdir(parents=True, exist_ok=False)
        self.events = EventLogger(self.path / "events.jsonl", capabilities)

    def write_json(self, name: str, value: BaseModel | dict[str, Any] | list[Any]) -> None:
        if "/" in name or "\\" in name or not name.endswith(".json"):
            raise ValueError("run artifact name must be a simple .json filename")
        payload = _jsonable(value)
        self._write_once(name, json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n")

    def write_text(self, name: str, value: str) -> None:
        if "/" in name or "\\" in name or not name.endswith(".md"):
            raise ValueError("run artifact name must be a simple .md filename")
        self._write_once(name, value, encoding="utf-8-sig")

    def _write_once(self, name: str, value: str, *, encoding: str = "utf-8") -> None:
        destination = self.path / name
        with destination.open("x", encoding=encoding) as handle:
            handle.write(value)


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value
