"""What the local Ollama server has loaded, and loading or unloading models on purpose.

Ollama keeps a model in memory after a request and splits it between GPU and CPU when video
memory runs short; both are invisible to the caller. These helpers make that visible
(`/api/ps`), load a model before the first paper instead of during it, and free memory when the
loop switches off. They never change which model answers or what it is asked.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from .adapters.base import AdapterError, AdapterUnavailable, Transport, urllib_transport

# Characters per token for sizing prompts before a call. English prose is about 4 characters
# per token; JSON, numbers and names run closer to 3, so 3 errs toward "does not fit".
CHARS_PER_TOKEN = 3.0
WARM_KEEP_ALIVE = "10m"


def estimate_tokens(*texts: str) -> int:
    """Upper-leaning token estimate: ASCII at 3 characters per token, and every other character
    (CJK, emoji, symbols) as a whole token. The token counts Ollama reports after each call are
    checked as well (`prompt_was_cut`), so an estimate that is still too low is caught there."""
    total = 0
    for text in texts:
        ascii_characters = sum(1 for character in text if ord(character) < 128)
        total += math.ceil(ascii_characters / CHARS_PER_TOKEN) + (len(text) - ascii_characters)
    return total


@dataclass(frozen=True)
class LoadedModel:
    name: str
    size: int
    size_vram: int
    context_length: int | None

    @property
    def gpu_share(self) -> float:
        return self.size_vram / self.size if self.size > 0 else 0.0

    def describe(self) -> str:
        context = f", context {self.context_length:,} tokens" if self.context_length else ""
        share = round(self.gpu_share * 100)
        where = "all on GPU" if share >= 100 else ("all on CPU" if share <= 0 else f"{share}% on GPU, rest on CPU")
        return f"{self.name}: {self.size / 1e9:.1f} GB, {where}{context}"


def _same_model(listed: str, wanted: str) -> bool:
    return listed == wanted or listed == f"{wanted}:latest" or f"{listed}:latest" == wanted


def loaded_models(endpoint: str, transport: Transport = urllib_transport,
                  timeout: float = 10.0) -> list[LoadedModel] | None:
    """Models Ollama holds in memory right now; None when it cannot say (not an empty list)."""
    try:
        status, body = transport("GET", f"{endpoint.rstrip('/')}/api/ps", None, timeout)
    except AdapterUnavailable:
        return None
    if status != 200 or not isinstance(body, dict):
        return None
    found = []
    for item in body.get("models") or []:
        if not isinstance(item, dict):
            continue
        context = item.get("context_length")
        found.append(LoadedModel(
            name=str(item.get("name") or item.get("model") or ""),
            size=int(item.get("size") or 0), size_vram=int(item.get("size_vram") or 0),
            context_length=context if isinstance(context, int) and context > 0 else None,
        ))
    return found


def loaded(endpoint: str, model: str, transport: Transport = urllib_transport) -> LoadedModel | None:
    """The loaded copy of `model`; None when it is not loaded or Ollama cannot say."""
    return next((item for item in loaded_models(endpoint, transport) or [] if _same_model(item.name, model)), None)


def loaded_context(endpoint: str, model: str, transport: Transport = urllib_transport) -> int | None:
    """The context window Ollama loaded `model` with; None when it is not loaded or this Ollama
    does not report one. Raises when Ollama cannot list its models, so a window check fails
    closed instead of trusting the configured value."""
    present = loaded_models(endpoint, transport)
    if present is None:
        raise AdapterError(f"could not read the loaded context window of {model} from Ollama (/api/ps)")
    item = next((item for item in present if _same_model(item.name, model)), None)
    return item.context_length if item is not None else None


def warm(endpoint: str, model: str, options: dict[str, Any] | None = None,
         transport: Transport = urllib_transport, timeout: float = 600.0, *, embedding: bool = False,
         keep_alive: str = WARM_KEEP_ALIVE) -> float:
    """Load `model` without generating anything; returns the seconds it took.

    `options` must match what later requests send (for example the same `num_ctx`), or
    Ollama loads the model a second time with the new settings. An embedding model cannot
    generate, so it is loaded through `/api/embed` with one short input instead. On a model
    that is already loaded this only resets how long Ollama keeps it (`keep_alive`).
    """
    payload: dict[str, Any] = {"model": model, "keep_alive": keep_alive}
    if options:
        payload["options"] = options
    if embedding:
        payload["input"] = "warm"
    started = perf_counter()
    path = "/api/embed" if embedding else "/api/generate"
    status, body = transport("POST", f"{endpoint.rstrip('/')}{path}", payload, timeout)
    if status != 200:
        raise AdapterError(f"Ollama could not load {model}: HTTP {status} {(body or {}).get('error', '')}".strip())
    return round(perf_counter() - started, 1)


def unload(endpoint: str, models: list[str], transport: Transport = urllib_transport) -> list[str]:
    """Ask Ollama to free the memory of each listed model that is loaded; returns those freed.

    Raises when Ollama cannot list its loaded models, so a failed cleanup is reported rather
    than mistaken for "nothing was loaded"."""
    present = loaded_models(endpoint, transport)
    if present is None:
        raise AdapterError(f"Ollama at {endpoint} did not list its loaded models; nothing was unloaded")
    freed, failed = [], []
    for model in dict.fromkeys(models):
        if not any(_same_model(item.name, model) for item in present):
            continue
        try:
            status, _body = transport("POST", f"{endpoint.rstrip('/')}/api/generate",
                                      {"model": model, "keep_alive": 0}, 30.0)
        except AdapterUnavailable as error:
            failed.append(f"{model} ({str(error)[:80]})")
            continue
        if status == 200:
            freed.append(model)
        else:
            failed.append(f"{model} (HTTP {status})")
    if failed:
        done = f"; freed {', '.join(freed)}" if freed else ""
        raise AdapterError(f"Ollama did not unload {', '.join(failed)}{done}")
    return freed


def window_problem(model: str, needed: int, configured: int, actual: int | None) -> str | None:
    """Why a prompt of `needed` tokens would be cut, or None when it fits."""
    if needed > configured:
        return (f"this request needs about {needed:,} tokens but {model} is set to "
                f"context_tokens = {configured:,}; raise context_tokens in models.toml or lower "
                "max_output_tokens")
    if actual is not None and actual < needed:
        return (f"Ollama is running {model} with a {actual:,}-token context, so it would silently "
                f"cut this {needed:,}-token request; set the environment variable "
                f"OLLAMA_CONTEXT_LENGTH={configured} and restart Ollama")
    return None


def prompt_was_cut(model: str, input_tokens: int | None, window: int, max_output: int) -> str | None:
    """Why Ollama's own prompt-token count shows the prompt filled the window, or None."""
    if input_tokens is None or input_tokens <= window - max_output:
        return None
    return (f"Ollama counted {input_tokens:,} prompt tokens for {model}, which leaves less than "
            f"max_output_tokens ({max_output:,}) of its {window:,}-token window, so the start of the "
            "prompt was probably cut; raise context_tokens (and OLLAMA_CONTEXT_LENGTH) or shorten the input")


# Ollama's reported prompt tokens over our estimate, measured on the PC on Oct 16: 0.57 for a whole
# abstract prompt, 0.60 for the whole full-text prompt (4,859 tokens by Ollama's log, estimate 8,113)
# and 0.25 once Ollama cut that prompt to its default 2,050-token window.
CUT_RATIO = 0.4
CUT_MIN_ESTIMATE = 1000   # below this a short prompt's count is too noisy to judge


def prompt_shrank(model: str, input_tokens: int | None, estimated: int) -> str | None:
    """Why Ollama's own prompt-token count shows it read far less than it was sent, or None.

    Works without context_tokens: when no window is configured, Ollama silently keeps only the
    end of a prompt that does not fit its default window, and the model answers from a fragment."""
    if input_tokens is None or estimated < CUT_MIN_ESTIMATE or input_tokens >= CUT_RATIO * estimated:
        return None
    return (f"Ollama counted only {input_tokens:,} prompt tokens for {model} but was sent about "
            f"{estimated:,}, so it cut the start of the prompt (its context window is too small). "
            "Set the environment variable OLLAMA_CONTEXT_LENGTH=16384, restart Ollama, and set "
            "context_tokens = 16384 under [researcher] and [verifier] in config/models.toml")
