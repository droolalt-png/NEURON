from __future__ import annotations

import json
import os
from typing import Any

from pydantic import BaseModel

from .base import AdapterError, AdapterUnavailable, HealthResult, HealthStatus, ModelAdapter
from .base import GenerationUsage, Transport, generation_usage, reasoning_text, require_complete
from .base import urllib_transport
from .. import ollama_runtime

OLLAMA_APIS = ("native", "openai")


class OllamaAdapter(ModelAdapter):
    """Ollama adapter.

    ``api="native"`` (the class default) calls ``/api/chat``; Ollama reports prompt/eval counts
    but no total, so the total is derived (basis "derived"), there is no response id, and the
    assurance gate rejects it. ``ModelEndpoint`` defaults Ollama to ``api="openai"`` instead.
    ``api="openai"`` calls Ollama's OpenAI-compatible ``/v1/chat/completions``, which returns
    ``usage.total_tokens`` and an ``id``; Ollama computes that total itself, and it is recorded
    as basis "reported" without any further check here.

    With ``context_tokens`` set, a request whose estimated prompt plus output cap would not
    fit is refused before it is sent instead of being cut silently by Ollama. The native API
    passes it as ``num_ctx``; the OpenAI-compatible API cannot, so the window Ollama actually
    loaded (``/api/ps``) is checked before and after the call.

    ``think`` (default off) is sent on every call: ``"think"`` on the native API and
    ``"reasoning_effort": "none"`` on the OpenAI-compatible one, so a thinking model answers
    straight away instead of spending its output tokens on hidden reasoning. Models that cannot
    think ignore it. Any reasoning Ollama still returns is counted in ``last_usage``.
    """

    def __init__(self, endpoint: str, model: str, timeout_seconds: float,
                 transport: Transport = urllib_transport, *, max_output_tokens: int = 4096,
                 api: str = "native", context_tokens: int | None = None, think: bool = False,
                 load_timeout_seconds: float | None = None):
        super().__init__(endpoint, model, timeout_seconds, transport,
                         max_output_tokens=max_output_tokens)
        if load_timeout_seconds is not None and load_timeout_seconds <= 0:
            raise ValueError("load_timeout_seconds must be positive")
        self.load_timeout_seconds = load_timeout_seconds
        if api not in OLLAMA_APIS:
            raise ValueError(f"Ollama api must be one of: {', '.join(OLLAMA_APIS)}")
        if context_tokens is not None and context_tokens <= max_output_tokens:
            raise ValueError("context_tokens must be larger than max_output_tokens")
        self.api = api
        self.context_tokens = context_tokens
        self.think = think
        self.last_identity = None
        # Recent prompts whose token count did not show a cut; see _check_after.
        self._read_whole: list[str] = []

    def health(self) -> HealthResult:
        self.last_identity = None
        try:
            status, body = self._request("GET", "/api/tags")
        except AdapterUnavailable as error:
            return HealthResult(HealthStatus.NOT_RUNNING, str(error))
        if status != 200:
            return HealthResult(HealthStatus.ERROR, f"Ollama health returned HTTP {status}")
        models = body.get("models") if isinstance(body, dict) else None
        models = [item for item in models if isinstance(item, dict)] if isinstance(models, list) else []
        names = {item.get("name") for item in models}
        if self.model not in names:
            return HealthResult(HealthStatus.MISSING, f"Ollama model not found: {self.model}")
        item = next(item for item in models if item.get("name") == self.model)
        self.last_identity = {"model": self.model, "digest": item.get("digest"),
                              "family": (item.get("details") or {}).get("family"),
                              "source": f"{self.endpoint}/api/tags"}
        return HealthResult(HealthStatus.READY, f"Ollama model available: {self.model}")

    def generate(self, system: str, user: str, response_model: type[BaseModel]) -> BaseModel:
        self.last_usage = GenerationUsage()
        self.last_completion = None
        health = self.health()
        if health.status is not HealthStatus.READY:
            raise AdapterUnavailable(health.detail)
        needed = self._tokens_needed(system, user, response_model)
        if self.api == "openai":
            self._check_window(needed)
            try:
                result = self._openai_chat(system, user, response_model, "Ollama",
                                           None if self.think else {"reasoning_effort": "none"})
            except AdapterError:
                # Invalid JSON is retried with the same prompt; its token count must still be checked and
                # remembered, or the retry's cached count would look like a cut prompt.
                if self.last_usage.input_tokens is not None:
                    self._check_after(needed, system + user)
                raise
            self._check_after(needed, system + user)   # the call may have loaded the model with another window
            return result
        if self.context_tokens is not None:
            self._check_window(needed, loaded=False)
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "think": self.think,
            "format": response_model.model_json_schema(),
            "options": {"temperature": 0.1, "num_predict": self.max_output_tokens},
        }
        payload["options"].update(self.load_options())
        status, body = self._request("POST", "/api/chat", payload)
        if status != 200:
            raise AdapterError(f"Ollama request failed with HTTP {status}")
        try:
            message = body["message"]
            content = message["content"]
        except (KeyError, TypeError) as error:
            raise AdapterError("Ollama response missing message content") from error
        # The native API reports no total and no response identifier; the total is derived
        self.last_completion = content if isinstance(content, str) else None
        # only when both parts are known and labelled "derived" (the gate rejects that basis).
        self.last_usage = generation_usage(
            body.get("prompt_eval_count"), body.get("eval_count"),
            len(content) if isinstance(content, str) else None,
            stop_reason=body.get("done_reason"), reasoning=reasoning_text(message),
        )
        # A non-streamed reply is final only with "done": true; anything else is a fragment.
        require_complete("Ollama", body.get("done") is True, self.last_usage)
        # Ollama clamps num_ctx to the model's trained context, so check what it really loaded.
        self._check_after(needed, system + user)
        return self._parse_content(content, response_model)

    def _request(self, method: str, path: str,
                 payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        """A request that would first load the model from disk may wait load_timeout_seconds."""
        timeout = self.timeout_seconds
        if (method == "POST" and self.load_timeout_seconds is not None
                and self.load_timeout_seconds > timeout
                and ollama_runtime.loaded(self.endpoint, self.model, self.transport) is None):
            timeout = self.load_timeout_seconds   # not loaded, or Ollama cannot say: allow for the load
        return self.transport(method, f"{self.endpoint}{path}", payload, timeout)

    def load_options(self) -> dict:
        """Options that decide how Ollama loads this model; every request and warm-up sends the same."""
        return {"num_ctx": self.context_tokens} if self.api == "native" and self.context_tokens else {}

    def _tokens_needed(self, system: str, user: str, response_model: type[BaseModel]) -> int:
        schema = json.dumps(response_model.model_json_schema(), separators=(",", ":"))
        return ollama_runtime.estimate_tokens(system, user, schema) + self.max_output_tokens

    def _check_window(self, needed: int, *, loaded: bool = True) -> int | None:
        """Refuse a request that would not fit; returns the window Ollama actually loaded, if known.
        An unreadable /api/ps fails the check rather than trusting the configured window."""
        if self.context_tokens is None:
            return None
        actual = (ollama_runtime.loaded_context(self.endpoint, self.model, self.transport)
                  if loaded else None)
        problem = ollama_runtime.window_problem(self.model, needed, self.context_tokens, actual)
        if problem:
            raise AdapterError(f"prompt would be cut: {problem}")
        return actual

    def _check_after(self, needed: int, prompt: str = "") -> None:
        """After a call: the loaded window, then Ollama's own prompt-token count against it.
        With no window configured, only the count against what was sent can show a cut prompt.

        Ollama reuses its KV cache for a prompt that starts like the previous one, and may then
        count only the newly read tokens. So the part of this prompt that matches a recent prompt
        that passed this check is left out of the estimate, and a resend of the same prompt (a retry
        after bad JSON, a paper read again) is not mistaken for a cut one."""
        if self.context_tokens is None:
            cached = max((os.path.commonprefix([seen, prompt]) for seen in self._read_whole), key=len, default="")
            expected = max(0, needed - self.max_output_tokens - ollama_runtime.estimate_tokens(cached))
            shrank = ollama_runtime.prompt_shrank(self.model, self.last_usage.input_tokens, expected)
            if shrank:
                raise AdapterError(f"prompt was cut: {shrank}")
            if prompt and self.last_usage.input_tokens is not None:
                self._read_whole = [*self._read_whole[-7:], prompt]   # its uncached part was not cut
            return
        actual = self._check_window(needed)
        problem = ollama_runtime.prompt_was_cut(self.model, self.last_usage.input_tokens,
                                                actual or self.context_tokens, self.max_output_tokens)
        if problem:
            raise AdapterError(f"prompt was cut: {problem}")
