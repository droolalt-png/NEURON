from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from .retrieval import RetrievalLimits


class ModelEndpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: Literal["llamacpp", "ollama"]
    endpoint: str
    model: str
    timeout_seconds: float = Field(default=120.0, gt=0)
    # Ollama only: how long a request may wait when the model is not loaded yet, so the wait
    # includes reading it from disk (2026-12: 134 s from a hard disk, against a 180 s timeout).
    # Unset: timeout_seconds for every request, as before. Ollama's /api/ps says what is loaded.
    load_timeout_seconds: float | None = Field(default=None, gt=0, le=3600)
    max_output_tokens: int = Field(default=4096, ge=64, le=32768, strict=True)
    # Ollama only: the context window (prompt plus answer, in tokens) this role's requests are
    # sized for. Without it Ollama uses its own default (4,096 tokens on most PCs) and silently
    # cuts the start of a longer prompt. Set, a request that would not fit fails before it is
    # sent, the native API passes it as num_ctx, and the OpenAI-compatible API (which cannot
    # pass it) checks the window Ollama actually loaded (set OLLAMA_CONTEXT_LENGTH to match).
    context_tokens: int | None = Field(default=None, ge=2048, le=262144, strict=True)
    # Ollama only: "openai" (the default for Ollama) calls its OpenAI-compatible
    # /v1/chat/completions, which reports usage.total_tokens; "native" calls /api/chat, which
    # reports no total. Unset means "openai" for Ollama and "native" (not applicable) otherwise.
    api: Literal["native", "openai"] | None = None
    # Ollama only: let a thinking model (qwen3.5, granite4.2, ...) think before it answers.
    # Off by default: thinking spends output tokens on hidden reasoning, so the output cap can run
    # out before any answer (the 2026-10-22 loop: 4,096 tokens, 0 visible characters, twice).
    think: bool = Field(default=False, strict=True)
    # llama.cpp only: apply this LoRA adapter (its --lora position in the llama-server command,
    # from 0) to this role's requests. Unset means the base model. Self-learning adapters are
    # for the researcher; leave the verifier unset so it stays the frozen base (self_learning.py).
    lora_id: int | None = Field(default=None, ge=0, strict=True)
    # Optional pins checked by identity.py (and doctor) before a launch. llama.cpp: the GGUF file and
    # binary are hashed (SHA-256) and the running server's /props must name the same file. Ollama:
    # model_sha256 is the SHA-256 of the weights blob (its blobs/sha256-<hash> name), and model_path the
    # Ollama models folder (e.g. ~/.ollama/models) where that blob is hashed at launch.
    model_path: str | None = None
    model_sha256: str | None = None
    family: str | None = None
    server_binary: str | None = None
    server_binary_sha256: str | None = None

    @field_validator("endpoint")
    @classmethod
    def local_http_only(cls, value: str) -> str:
        parsed = urlparse(value)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("model endpoints must use HTTP on the local loopback interface")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("model endpoints must not contain credentials, queries, or fragments")
        return value.rstrip("/")

    @field_validator("model_sha256", "server_binary_sha256")
    @classmethod
    def sha256_hex(cls, value: str | None) -> str | None:
        if value is not None and (len(value) != 64 or any(c not in "0123456789abcdef" for c in value)):
            raise ValueError("a sha256 pin must be 64 lowercase hex characters")
        return value

    @model_validator(mode="after")
    def api_applies_to_ollama_only(self) -> "ModelEndpoint":
        if self.api is None:
            self.api = "openai" if self.provider == "ollama" else "native"
        elif self.api != "native" and self.provider != "ollama":
            raise ValueError('api = "openai" applies to provider "ollama" only')
        if self.think and self.provider != "ollama":
            raise ValueError('think applies to provider "ollama" only')
        if self.load_timeout_seconds is not None and self.provider != "ollama":
            raise ValueError('load_timeout_seconds applies to provider "ollama" only')
        if self.lora_id is not None and self.provider != "llamacpp":
            raise ValueError('lora_id applies to provider "llamacpp" only')
        pins = (self.model_path, self.model_sha256, self.family, self.server_binary, self.server_binary_sha256)
        if any(pins) and self.provider not in {"llamacpp", "ollama"}:
            raise ValueError('model_path, model_sha256, family and server_* pins apply to "llamacpp" and "ollama" only')
        if self.context_tokens is not None:
            if self.provider != "ollama":
                raise ValueError('context_tokens applies to provider "ollama" only')
            if self.context_tokens < self.max_output_tokens + 1024:
                raise ValueError("context_tokens must leave at least 1024 tokens of prompt "
                                 "beyond max_output_tokens")
        if self.model_sha256 and not self.model_path:
            raise ValueError("model_sha256 needs model_path")
        if self.server_binary_sha256 and not self.server_binary:
            raise ValueError("server_binary_sha256 needs server_binary")
        return self


class Limits(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_sources: int = Field(default=8, ge=1)
    # One research round is all the orchestrator runs; a higher value only hid BUDGET_EXHAUSTED.
    max_research_rounds: int = Field(default=1, ge=1, le=1, strict=True)
    max_verifier_retries: int = Field(default=1, ge=0, le=1, strict=True)
    # Empty keeps the immediate verifier retry; otherwise waits are in seconds.
    verifier_retry_backoff: list[float] = Field(default_factory=list)
    max_failures: int = Field(default=2, ge=1)
    context_character_budget: int = Field(default=48_000, ge=1_000)

    @field_validator("verifier_retry_backoff")
    @classmethod
    def valid_verifier_retry_backoff(cls, value: list[float]) -> list[float]:
        if len(value) > 5 or any(not 0 < wait <= 60 for wait in value):
            raise ValueError("verifier retry backoff requires at most 5 waits between 0 and 60 seconds")
        return value


class Paths(BaseModel):
    model_config = ConfigDict(extra="forbid")
    runs: str = "runs"
    cache: str = "cache"
    database: str = "data/neuron.db"


class Training(BaseModel):
    model_config = ConfigDict(extra="forbid")
    owner_labels_only: bool = Field(default=False, strict=True)
    adapter_paused: bool = Field(default=False, strict=True)


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    researcher: ModelEndpoint
    verifier: ModelEndpoint
    limits: Limits = Field(default_factory=Limits)
    paths: Paths = Field(default_factory=Paths)
    retrieval: RetrievalLimits = Field(default_factory=RetrievalLimits)
    feed_response_cache: bool = Field(default=False, strict=True)
    single_tab_ui: bool = Field(default=False, strict=True)
    # Desktop: first-run hint in Live activity, a plain message when Save findings is empty, a note
    # when a lane click is ignored while reading runs, and a hint under the chart before any reading.
    ui_hints: bool = Field(default=False, strict=True)
    # Desktop: Ctrl+R reads one paper, Ctrl+S opens Save findings, Ctrl+L returns to Live learning.
    ui_shortcuts: bool = Field(default=False, strict=True)
    # Desktop: clicking the goals line opens a Goals view in the panel instead of a dialog box.
    ui_goals_view: bool = Field(default=False, strict=True)
    # Self-coding hand-off: accepting a What-it-learned proposal also writes a task card to
    # docs/focus/auto/ for the build loop (weakness_cards). No code changes automatically.
    proposal_task_cards: bool = Field(default=False, strict=True)
    sentence_citations: bool = Field(default=False, strict=True)
    span_checker: bool = Field(default=False, strict=True)
    # Use the shorter system prompts in prompts/compact/ (same rules, fewer tokens per call).
    compact_prompts: bool = Field(default=False, strict=True)
    # Ask both roles for single-line JSON (fewer output tokens; same answer).
    compact_replies: bool = Field(default=False, strict=True)
    # Drops provenance metadata (url, retrieved_at, content hash, duplicate source_title) from model prompts; run files keep it.
    lean_sources: bool = Field(default=False, strict=True)
    # Verifier: claims whose words are >= 80% in a valid cited quote (no dropped hedges) pass without a call.
    near_quote_pass: bool = Field(default=False, strict=True)
    # Verifier: claims whose quote is not in the source fail before the call (they could never pass),
    # each claim is shown with its own evidence only, and rationales are asked to be short.
    lean_checker: bool = Field(default=False, strict=True)
    # Fail claims whose cited quotations are all background before verification.
    result_gate: bool = Field(default=False, strict=True)
    # Fail claims naming entities absent from their cited sources.
    entity_gate: bool = Field(default=False, strict=True)
    # Injection guard (untrusted.py): a claim or cited quotation that reads as an order to an AI fails
    # before the verifier, no finding from a source with a hidden channel or an order to this pipeline
    # can PASS (it ends UNCERTAIN), and the screener skips such a paper before JEV reads it. It only
    # rejects; it never changes a prompt. Measure with `python -m neuron_workbench.untrusted runs`.
    injection_gate: bool = Field(default=False, strict=True)
    # Wrap source text in per-call markers both models are told to read as data, and name sources that
    # carry text aimed at an AI. Changes the prompts, so it is off until a PC replay measures it.
    untrusted_fence: bool = Field(default=False, strict=True)
    # Add the background-result rule to the verifier prompt.
    result_rule_prompt: bool = Field(default=False, strict=True)
    lab_feed: bool = Field(default=False, strict=True)
    # More like this / Read further may also follow papers whose findings the verifier passed but the
    # owner has not approved yet (off: approved only).
    seed_from_passed: bool = Field(default=False, strict=True)
    # Explore More: Semantic Scholar is also asked about s2: and Europe PMC PubMed / PubMed Central
    # papers (More like this, Read further), and exploration plans may start from chosen papers.
    explore_more: bool = Field(default=False, strict=True)
    # Self-study (self_study.py): exploration plans about Neuron's own methods, and proposals from the
    # findings you approve, each tied to a file, a paper and a measurement. It never edits code.
    self_study: bool = Field(default=False, strict=True)
    training: Training = Field(default_factory=Training)

    @model_validator(mode="after")
    def verifier_stays_frozen(self) -> "AppConfig":
        if self.verifier.lora_id is not None:
            raise ValueError("the verifier must stay the frozen base model: remove lora_id from [verifier]")
        return self


def load_config(path: Path) -> AppConfig:
    # utf-8-sig: a file saved with a BOM (PowerShell 5, older Notepad) is still valid TOML to us.
    return AppConfig.model_validate(tomllib.loads(path.read_text(encoding="utf-8-sig")))


def database_path(root: Path, config_path: Path) -> Path:
    """The memory database the desktop uses: ``paths.database`` from the config, else the default.

    Its directory also holds loop.db, pending.db and explore.db, so every entry point that
    resolves stores through here reads and writes the same files as the desktop.
    """
    config_path = root / config_path
    database = load_config(config_path).paths.database if config_path.is_file() else Paths().database
    return (root / database).resolve()


def runs_path(root: Path, config_path: Path) -> Path:
    """The run artifact directory (``paths.runs``), resolved the same way as database_path."""
    config_path = root / config_path
    runs = load_config(config_path).paths.runs if config_path.is_file() else Paths().runs
    return (root / runs).resolve()


OLLAMA_ENDPOINT = "http://127.0.0.1:11434"   # Ollama's own default address
JEV_OLLAMA_MODEL = "qwen2.5:7b"               # the JEV model validated on the hand-labeled set (86%)


def ollama_endpoint(config: AppConfig, endpoint: str | None = None) -> str:
    """Where Ollama-only clients (JEV, embeddings) send requests: their own endpoint, else the
    researcher's when the researcher runs on Ollama, else Ollama's default address. Never a
    llama.cpp server, which doesn't serve Ollama's /api/chat or /api/embed."""
    if endpoint:
        return endpoint
    return config.researcher.endpoint if config.researcher.provider == "ollama" else OLLAMA_ENDPOINT


def jev_ollama_model(config: AppConfig, model: str | None = None) -> str:
    """JEV's Ollama model: its own, else the researcher's when that is an Ollama model, else qwen2.5:7b."""
    if model:
        return model
    return config.researcher.model if config.researcher.provider == "ollama" else JEV_OLLAMA_MODEL


def default_config_path(root: Path) -> Path:
    """The owner's ``config/models.toml`` when present (as the desktop uses), else the example.

    The public repo has no config folder: there the same two files sit at the top of the checkout.
    """
    example = Path("config/models.example.toml")
    for path in (Path("config/models.toml"), example, Path("models.toml"), Path("models.example.toml")):
        if (root / path).is_file():
            return path
    return example
