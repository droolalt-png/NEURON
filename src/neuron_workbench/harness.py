"""Which harness made a run: the prompts, models and settings around the models, as one ID.

A harness is everything around the model weights that decides what a read does: the
researcher and verifier prompts, which model plays each role and how it is called, the
limits, the retrieval settings and the citation mode. Harness² (Xu et al., 2026) tunes these
and keeps the weights fixed; Neuron cannot compare two harnesses, or attribute a change in
cost or quality to one of them, unless every run says which harness made it.

    harness = describe(config, researcher_prompt, verifier_prompt, memory_context=context.harness_settings())
    harness["harness_id"]      # "H-" + 12 hex characters; the same inputs give the same ID

Each component is hashed on its own, so two harnesses can be compared component by
component (diff) and a change can be named ("only the verifier prompt changed"). Endpoints
are left out: moving Ollama to another port does not change what a read does.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from .config import AppConfig

# Settings that say where a model is, not how it reads; they never change a run's behaviour.
_WHERE = {"endpoint", "timeout_seconds", "load_timeout_seconds", "model_path", "server_binary",
          "server_binary_sha256"}


def _digest(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False,
                                                          separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def components(config: AppConfig, researcher_prompt: str, verifier_prompt: str, *,
               memory_context: bool | dict = False, focused_evidence: bool = False) -> dict[str, Any]:
    """The harness, one entry per component that can be changed on its own."""
    settings = config.model_dump(mode="json", exclude={"paths"})
    roles = {role: {k: v for k, v in settings.pop(role).items() if k not in _WHERE}
             for role in ("researcher", "verifier")}
    return {
        "researcher_prompt": _digest(researcher_prompt),
        "verifier_prompt": _digest(verifier_prompt),
        "researcher_model": roles["researcher"],
        "verifier_model": roles["verifier"],
        # Everything else in the config (limits, retrieval, sentence_citations and any flag added
        # later) counts, so a new setting can never change reads without changing the ID.
        "settings": settings,
        # True/False, or the settings that decide what prior findings the researcher sees
        # (MemoryContext.harness_settings()); two runs with different ones are different harnesses.
        "memory_context": memory_context,
        "focused_evidence": focused_evidence,
    }


def describe(config: AppConfig, researcher_prompt: str, verifier_prompt: str, *,
             memory_context: bool | dict = False, focused_evidence: bool = False) -> dict[str, Any]:
    parts = components(config, researcher_prompt, verifier_prompt,
                       memory_context=memory_context, focused_evidence=focused_evidence)
    return {"harness_id": "H-" + _digest(parts), "components": parts}


def diff(left: dict, right: dict) -> list[str]:
    """The components two harness descriptions disagree on, in a fixed order."""
    a, b = left.get("components", {}), right.get("components", {})
    return [name for name in sorted(set(a) | set(b)) if a.get(name) != b.get(name)]
