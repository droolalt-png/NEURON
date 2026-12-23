from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from pydantic import BaseModel


class HealthStatus(StrEnum):
    READY = "READY"
    NOT_RUNNING = "NOT RUNNING"
    MISSING = "MISSING"
    ERROR = "ERROR"


@dataclass(frozen=True)
class HealthResult:
    status: HealthStatus
    detail: str


class AdapterError(RuntimeError):
    pass


class AdapterUnavailable(AdapterError):
    pass


@dataclass(frozen=True)
class GenerationUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    output_characters: int | None = None
    total_tokens: int | None = None
    # "reported" by the backend, "derived" as input + output, "invalid" when the backend
    # reported a malformed total, or None when unknown.
    total_tokens_basis: str | None = None
    # Backend-issued response identifier; None when the backend reports none.
    provider_call_id: str | None = None
    # Backend-reported reason generation ended ("stop", "length", ...); None when not reported.
    stop_reason: str | None = None
    # Characters of hidden reasoning the backend returned outside the answer (Ollama's "reasoning"
    # or "thinking", llama.cpp's "reasoning_content"); None when it returned none.
    reasoning_characters: int | None = None


def token_count(value: Any) -> int | None:
    # Missing/invalid backend metrics are unknown, never fabricated zeroes.
    return value if type(value) is int and value >= 0 else None


def usage_gaps(usage: GenerationUsage) -> list[str]:
    """Names of the token measurements that are missing, zero or not backend-reported.

    An empty list means prompt, completion and total counts were all measured and the total
    carries basis "reported". Gaps are listed, never filled in with zeroes.
    """
    gaps = [name for name in ("input_tokens", "output_tokens", "total_tokens")
            if not getattr(usage, name)]
    if usage.total_tokens is not None and usage.total_tokens_basis != "reported":
        gaps.append("total_tokens_basis")
    return gaps


def generation_usage(input_tokens: Any, output_tokens: Any, output_characters: int | None, *,
                     total_tokens: Any = None, provider_call_id: Any = None,
                     stop_reason: Any = None, reasoning: Any = None) -> GenerationUsage:
    input_count, output_count = token_count(input_tokens), token_count(output_tokens)
    total, basis = token_count(total_tokens), None
    if total is not None:
        # A reported total is kept as reported, even when inconsistent, so review can reject it.
        basis = "reported"
    elif total_tokens is not None:
        # A malformed reported total is never replaced by a derived one; it stays unknown.
        basis = "invalid"
    elif input_count is not None and output_count is not None:
        total, basis = input_count + output_count, "derived"
    call_id = provider_call_id if isinstance(provider_call_id, str) and provider_call_id.strip() else None
    reason = stop_reason if isinstance(stop_reason, str) and stop_reason.strip() else None
    thought = len(reasoning) if isinstance(reasoning, str) and reasoning else None
    return GenerationUsage(input_count, output_count, output_characters, total, basis, call_id, reason,
                           thought)


def reasoning_text(message: Any) -> str | None:
    """The hidden reasoning a backend returned beside the answer, under any of its known names."""
    if not isinstance(message, dict):
        return None
    for key in ("reasoning", "reasoning_content", "thinking"):
        if isinstance(message.get(key), str) and message[key]:
            return message[key]
    return None


def require_complete(backend: str, finished: bool, usage: GenerationUsage) -> None:
    """Refuse output the backend did not report as a normal, complete stop.

    A response cut short (token limit, unload, an aborted or unfinished generation) is a
    processing failure, not a model answer; it is never parsed or partially accepted.
    """
    if usage.stop_reason == "length":
        if not usage.output_characters:   # an empty or missing answer
            # Every output token went somewhere other than the answer: hidden reasoning when the
            # backend says so, otherwise unknown. The text says which, so a report can tell.
            spent = (f"{usage.reasoning_characters} characters of hidden reasoning"
                     if usage.reasoning_characters else "no reasoning text returned")
            raise AdapterError("model reached output-token limit with no visible answer "
                               f"({spent}); partial output is not accepted")
        raise AdapterError("model reached output-token limit; partial output is not accepted")
    if not finished or usage.stop_reason not in (None, "stop"):
        raise AdapterError(
            f"{backend} returned an incomplete response (stop reason {usage.stop_reason or 'not reported'}, "
            f"{usage.output_characters} output characters); partial output is not accepted")


Transport = Callable[[str, str, dict[str, Any] | None, float], tuple[int, dict[str, Any]]]

JSON_FENCE = re.compile(r"\A\s*```(?:json)?[ \t]*\r?\n(?P<body>.*?)\r?\n```\s*\Z", re.DOTALL | re.IGNORECASE)
# Reasoning models (qwen3 on Ollama or llama.cpp) may lead with one <think> block; only that is dropped.
THINK_BLOCK = re.compile(r"\A\s*<think>.*?</think>", re.DOTALL)


def urllib_transport(method: str, url: str, payload: dict[str, Any] | None,
                     timeout: float) -> tuple[int, dict[str, Any]]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            raw, status = response.read(), response.status
        try:
            body = raw.decode("utf-8")
            return status, json.loads(body) if body else {}
        except ValueError as error:   # UnicodeDecodeError and JSONDecodeError
            # Something other than the model server answered on this port.
            raise AdapterUnavailable(f"{url} did not answer with JSON (HTTP {status})") from error
    except HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(body)
        except json.JSONDecodeError:
            detail = {"error": body}
        return error.code, detail
    except (URLError, TimeoutError, OSError) as error:
        raise AdapterUnavailable(str(error)) from error


class ModelAdapter(ABC):
    def __init__(self, endpoint: str, model: str, timeout_seconds: float,
                 transport: Transport = urllib_transport, *, max_output_tokens: int = 4096):
        parsed = urlparse(endpoint)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("model adapter endpoints must use HTTP on the local loopback interface")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("model adapter endpoints must not contain credentials, queries, or fragments")
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.transport = transport
        if type(max_output_tokens) is not int or not 64 <= max_output_tokens <= 32768:
            raise ValueError("max_output_tokens must be an integer from 64 to 32768")
        self.max_output_tokens = max_output_tokens
        self.last_usage = GenerationUsage()
        self.last_completion: str | None = None

    @abstractmethod
    def health(self) -> HealthResult:
        raise NotImplementedError

    @abstractmethod
    def generate(self, system: str, user: str, response_model: type[BaseModel]) -> BaseModel:
        raise NotImplementedError

    def _request(self, method: str, path: str,
                 payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        return self.transport(method, f"{self.endpoint}{path}", payload, self.timeout_seconds)

    def _openai_chat(self, system: str, user: str, response_model: type[BaseModel],
                     backend: str, extra: dict | None = None) -> BaseModel:
        """One OpenAI-compatible /v1/chat/completions call with strict JSON-schema output.

        Usage is taken from the backend's own ``usage`` block; a reported ``total_tokens`` is
        recorded with basis "reported" (the backend computed it, this code does not).
        """
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "temperature": 0.1,
            "max_tokens": self.max_output_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": response_model.__name__,
                    "strict": True,
                    "schema": response_model.model_json_schema(),
                },
            },
        }
        payload.update(extra or {})
        status, body = self._request("POST", "/v1/chat/completions", payload)
        if status != 200:
            raise AdapterError(f"{backend} request failed with HTTP {status}")
        try:
            choice = body["choices"][0]
            message = choice["message"]
            content = message["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise AdapterError(f"{backend} response missing message content") from error
        usage = body.get("usage") or {}
        self.last_completion = content if isinstance(content, str) else None
        if not isinstance(usage, dict):
            usage = {}
        self.last_usage = generation_usage(
            usage.get("prompt_tokens"), usage.get("completion_tokens"),
            len(content) if isinstance(content, str) else None,
            total_tokens=usage.get("total_tokens"), provider_call_id=body.get("id"),
            stop_reason=choice.get("finish_reason") if isinstance(choice, dict) else None,
            reasoning=reasoning_text(message),
        )
        # OpenAI-compatible servers (llama.cpp, Ollama) always name a finish reason when done.
        require_complete(backend, self.last_usage.stop_reason is not None, self.last_usage)
        if not isinstance(content, str):
            raise AdapterError(f"{backend} response missing message content")
        return self._parse_content(content, response_model)

    @staticmethod
    def _parse_content(content: str, response_model: type[BaseModel]) -> BaseModel:
        content = THINK_BLOCK.sub("", content, count=1)
        match = JSON_FENCE.fullmatch(content)
        normalized = match.group("body") if match else content
        try:
            return response_model.model_validate_json(normalized)
        except Exception as error:
            errors = error.errors() if hasattr(error, "errors") else []
            if not normalized.strip() or any(
                item.get("type") == "json_invalid" and "EOF" in item.get("msg", "")
                for item in errors
            ):
                raise AdapterError(
                    f"model returned invalid structured output (reply cut off, incomplete JSON): {error}"
                ) from error
            raise AdapterError(f"model returned invalid structured output: {error}") from error
