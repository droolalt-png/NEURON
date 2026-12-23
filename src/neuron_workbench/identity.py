"""Model identity: prove which weights and which llama-server a run actually used.

For each llama.cpp role the configured GGUF file is hashed (SHA-256) and compared with the hash
pinned in the config. The running server is then asked (GET /props) which file it loaded, and that
file must be the same bytes. The llama-server binary is hashed and compared to its pin when one is
configured; the server's reported build string is recorded. The researcher and verifier must resolve
to different weights and different model families.

Everything fails closed: an unreadable file, an unreachable server, a missing pin under
``strict=True`` or a reply without a model path is a FAIL. Hashing is cached per file, so one
launch hashes each multi-GB file once, not once per call.

Ollama roles are fingerprinted by their weights blob: ``model_sha256`` pins the SHA-256 of the GGUF
blob in the Ollama models folder (``model_path``), and that blob file is hashed to the pin. Which
blob a model uses is read from Ollama's own /api/show (the Modelfile's FROM line), else from a
manifest. The /api/tags digest is only recorded: on Ollama 0.40 it is not always the hash of the
model's own manifest, and a model made from another one may have no manifest where expected.

Limits: /props and /api/tags report what the server says it loaded, not a signed attestation, and the build string
is a label, not proof of the binary on disk. This is evidence for the assurance gate, not a receipt
or a promotion clearance.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.request import ProxyHandler, Request, build_opener

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
_CHUNK = 8 * 1024 * 1024
_hash_cache: dict[tuple[str, int, int], str] = {}
_opener = build_opener(ProxyHandler({}))   # loopback only; never through a proxy

PropsFetcher = Callable[[str, float], dict]
TagsFetcher = Callable[[str, float], dict]
ShowFetcher = Callable[[str, str, float], dict]
_OLLAMA_MODEL_LAYER = "application/vnd.ollama.image.model"
_BLOB = re.compile(r"sha256[-:]([0-9a-f]{64})")


def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file, cached by (real path, size, mtime) so a launch hashes it once."""
    real = Path(path).resolve()
    stat = real.stat()
    key = (str(real), stat.st_size, stat.st_mtime_ns)
    if key not in _hash_cache:
        digest = hashlib.sha256()
        with real.open("rb") as handle:
            while chunk := handle.read(_CHUNK):
                digest.update(chunk)
        _hash_cache[key] = digest.hexdigest()
    return _hash_cache[key]


def fetch_props(endpoint: str, timeout: float) -> dict:
    with _opener.open(f"{endpoint.rstrip('/')}/props", timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    if not isinstance(body, dict):
        raise ValueError("/props did not return a JSON object")
    return body


def fetch_tags(endpoint: str, timeout: float) -> dict:
    with _opener.open(f"{endpoint.rstrip('/')}/api/tags", timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    if not isinstance(body, dict):
        raise ValueError("/api/tags did not return a JSON object")
    return body


def fetch_show(endpoint: str, model: str, timeout: float) -> dict:
    request = Request(f"{endpoint.rstrip('/')}/api/show", data=json.dumps({"model": model}).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
    with _opener.open(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    if not isinstance(body, dict):
        raise ValueError("/api/show did not return a JSON object")
    return body


def _no_latest(name: str) -> str:
    return name[:-len(":latest")] if name.endswith(":latest") else name


def ollama_manifest_path(models_dir: str | Path, model: str) -> Path:
    """Where Ollama keeps a model's manifest: "qwen3.5:4b" -> manifests/registry.ollama.ai/library/qwen3.5/4b."""
    name, _, tag = model.partition(":")
    parts = name.split("/")
    if len(parts) == 1:
        parts = ["registry.ollama.ai", "library", *parts]
    elif len(parts) == 2:
        parts = ["registry.ollama.ai", *parts]
    return Path(models_dir, "manifests", *parts, tag or "latest")


def reported_model_path(props: dict) -> str | None:
    """The model file a llama-server says it loaded (key differs across builds)."""
    path = props.get("model_path")
    if not path:
        settings = props.get("default_generation_settings")
        path = settings.get("model") if isinstance(settings, dict) else None
    return path if isinstance(path, str) and path else None


@dataclass
class RoleIdentity:
    role: str
    model: str
    checks: list[tuple[str, str, str]] = field(default_factory=list)
    digest: str | None = None            # SHA-256 of the weights file, set once it is read
    family: str | None = None
    model_path: str | None = None
    server_build: str | None = None
    server_binary_sha256: str | None = None

    def add(self, status: str, detail: str) -> None:
        self.checks.append((f"identity {self.role}", status, detail))

    @property
    def ok(self) -> bool:
        return all(status != FAIL for _n, status, _d in self.checks)

    def record(self) -> dict[str, Any]:
        """The dict stored as ``model_identity`` on MODEL_USAGE events (acceptance.py reads it)."""
        return {"model": self.model, "digest": self.digest, "family": self.family,
                "model_path": self.model_path, "server_build": self.server_build,
                "server_binary_sha256": self.server_binary_sha256, "source": "identity.py"}


@dataclass
class IdentityReport:
    roles: dict[str, RoleIdentity]
    checks: list[tuple[str, str, str]]

    @property
    def ok(self) -> bool:
        return all(status != FAIL for _n, status, _d in self.checks)

    def failures(self) -> list[str]:
        return [f"{name}: {detail}" for name, status, detail in self.checks if status == FAIL]


def _hash_or_none(path: str) -> tuple[str | None, str]:
    try:
        return sha256_file(path), ""
    except OSError as error:
        return None, str(error)


def _verify_role(role: str, settings: Any, props: dict | None, props_error: str,
                 strict: bool, show: Callable[[str], tuple[dict | None, str]] | None = None) -> RoleIdentity:
    out = RoleIdentity(role, settings.model, family=settings.family)
    if settings.provider == "ollama":
        _verify_ollama(out, settings, props, props_error, strict, show or (lambda _model: (None, "")))
        _verify_binary(out, settings, strict, "ollama")
        return out
    if settings.provider != "llamacpp":
        out.add(FAIL if strict else WARN,
                f"{settings.provider} models are not hashed here; the loaded weights are unproven")
        return out
    if not settings.model_path or not settings.model_sha256:
        out.add(FAIL if strict else WARN,
                "model_path and model_sha256 are not pinned in the config; the loaded weights are unproven")
        return out
    out.model_path = settings.model_path
    actual, error = _hash_or_none(settings.model_path)
    if actual is None:
        out.add(FAIL, f"cannot read {settings.model_path}: {error}")
        return out
    out.digest = actual
    if actual != settings.model_sha256:
        out.add(FAIL, f"{settings.model_path} hashes to {actual[:16]}..., pinned {settings.model_sha256[:16]}...")
    else:
        out.add(PASS, f"{Path(settings.model_path).name} matches pinned sha256 {actual[:16]}...")

    if props is None:
        out.add(FAIL, f"cannot ask {settings.endpoint}/props which file is loaded: {props_error}")
    else:
        loaded = reported_model_path(props)
        out.server_build = str(props.get("build_info") or "") or None
        if loaded is None:
            out.add(FAIL, "server /props reports no model path; cannot confirm which file loaded")
        elif os.path.realpath(loaded) == os.path.realpath(settings.model_path):
            out.add(PASS, f"server loaded {loaded}")
        else:
            other, error = _hash_or_none(loaded)
            if other is None:
                out.add(FAIL, f"server loaded {loaded}, not the configured file, and it cannot be read to compare: {error}")
            elif other != actual:
                out.add(FAIL, f"server loaded a different file: {loaded} ({other[:16]}...)")
            else:
                out.add(PASS, f"server loaded {loaded} (same bytes as the configured file)")
        if out.server_build is None:
            out.add(WARN, "server reports no build_info")

    _verify_binary(out, settings, strict, "llama-server")
    return out


def _manifest_blob(manifest: Path) -> str | None:
    """The weights blob digest a manifest names, or None when it cannot be read or names none."""
    try:
        layers = json.loads(manifest.read_text("utf-8")).get("layers") or []
        layer = next(item for item in layers if isinstance(item, dict) and item.get("mediaType") == _OLLAMA_MODEL_LAYER)
        found = _BLOB.fullmatch(str(layer["digest"]).replace("sha256:", "sha256-"))
    except (OSError, ValueError, StopIteration, KeyError, AttributeError):
        return None
    return found.group(1) if found else None


def ollama_weights_blob(show: dict | None, models_dir: str | Path, model: str) -> tuple[str | None, str]:
    """Which weights blob Ollama serves for ``model``, and where that was read.

    First Ollama's own answer (/api/show: the FROM line of the Modelfile names the blob), then the
    manifest at its usual place. Returns (None, why) when neither names a blob.
    """
    modelfile = show.get("modelfile") if isinstance(show, dict) else None
    if isinstance(modelfile, str):
        for line in modelfile.splitlines():
            if line.strip().upper().startswith("FROM "):
                found = _BLOB.search(line)
                if found:
                    return found.group(1), "Ollama /api/show"
    if not models_dir:
        return None, "/api/show names no weights blob and model_path (the Ollama models folder) is not set"
    manifest = ollama_manifest_path(models_dir, model)
    blob = _manifest_blob(manifest)
    if blob:
        return blob, f"manifest {manifest}"
    return None, f"/api/show names no weights blob and {manifest} is missing or names none"


def _verify_ollama(out: RoleIdentity, settings: Any, tags: dict | None, tags_error: str, strict: bool,
                   show: Callable[[str], tuple[dict | None, str]]) -> None:
    if tags is None:
        out.add(FAIL, f"cannot ask {settings.endpoint}/api/tags which model is installed: {tags_error}")
        return
    models = tags.get("models")
    entry = next((item for item in models if isinstance(item, dict)
                  and _no_latest(str(item.get("name") or item.get("model") or "")) == _no_latest(settings.model)),
                 None) if isinstance(models, list) else None
    if entry is None:
        out.add(FAIL, f"Ollama does not list {settings.model}")
        return
    details = entry.get("details") if isinstance(entry.get("details"), dict) else {}
    out.family = settings.family or details.get("family") or None
    shown, show_error = show(settings.model)
    blob_name, source = ollama_weights_blob(shown, settings.model_path or "", settings.model)
    if not settings.model_sha256 or not settings.model_path:
        hint = (f"weights blob {blob_name}, from {source}" if blob_name
                else f"the 64-hex name of its weights blob; none found: {source}")
        out.add(FAIL if strict else WARN,
                f"model_sha256 ({hint}) and model_path (the Ollama models folder) are not pinned in the "
                "config; the loaded weights are unproven")
        return
    if blob_name is None:
        out.add(FAIL, f"cannot tell which weights blob Ollama serves for {settings.model}: {source}"
                      + (f"; /api/show failed: {show_error}" if show_error else ""))
        return
    blob = Path(settings.model_path, "blobs", f"sha256-{blob_name}")
    out.model_path = str(blob)
    if blob_name != settings.model_sha256:
        out.add(FAIL, f"Ollama serves {settings.model} from blob {blob_name[:16]}... ({source}), "
                      f"pinned {settings.model_sha256[:16]}...")
        return
    weights, error = _hash_or_none(str(blob))
    if weights is None:
        out.add(FAIL, f"cannot read the weights blob {blob}: {error}")
    elif weights != settings.model_sha256:
        out.add(FAIL, f"weights blob {blob.name} hashes to {weights[:16]}..., pinned {settings.model_sha256[:16]}...")
    else:
        out.digest = weights
        out.add(PASS, f"{settings.model}: weights blob matches the pin {weights[:16]}... (blob named by {source})")


def _verify_binary(out: RoleIdentity, settings: Any, strict: bool, server: str) -> None:
    if settings.server_binary:
        binary, error = _hash_or_none(settings.server_binary)
        out.server_binary_sha256 = binary
        pin = settings.server_binary_sha256
        if binary is None:
            out.add(FAIL, f"cannot read {server} binary {settings.server_binary}: {error}")
        elif pin is None:
            out.add(FAIL if strict else WARN, f"{server} binary not pinned; it hashes to {binary}")
        elif binary != pin:
            out.add(FAIL, f"{server} binary hashes to {binary[:16]}..., pinned {pin[:16]}...")
        else:
            out.add(PASS, f"{server} binary matches pinned sha256 {binary[:16]}...")
    elif strict:
        out.add(FAIL, f"server_binary is not set; the {server} that loaded the model is unproven")


def verify_identity(config: Any, *, strict: bool = False, timeout: float = 5.0,
                    props_fetcher: PropsFetcher = fetch_props,
                    tags_fetcher: TagsFetcher | None = None,
                    show_fetcher: ShowFetcher | None = None) -> IdentityReport:
    """Check researcher and verifier. ``strict`` makes a missing pin a FAIL (the launch gate)."""
    cache: dict[str, tuple[dict | None, str]] = {}
    roles: dict[str, RoleIdentity] = {}
    for role in ("researcher", "verifier"):
        settings = getattr(config, role)
        props, error = None, ""
        if settings.provider in {"llamacpp", "ollama"}:
            fetch = props_fetcher if settings.provider == "llamacpp" else (tags_fetcher or fetch_tags)
            if settings.endpoint not in cache:
                try:
                    cache[settings.endpoint] = (fetch(settings.endpoint, timeout), "")
                except Exception as exc:   # unreachable, bad JSON, HTTP error: all fail closed
                    cache[settings.endpoint] = (None, str(exc))
            props, error = cache[settings.endpoint]

        def show(model: str, endpoint: str = settings.endpoint) -> tuple[dict | None, str]:
            try:
                return (show_fetcher or fetch_show)(endpoint, model, timeout), ""
            except Exception as exc:   # an older Ollama or a refused call: fall back to the manifest
                return None, str(exc)
        roles[role] = _verify_role(role, settings, props, error, strict, show)

    checks = [check for item in roles.values() for check in item.checks]
    res, ver = roles["researcher"], roles["verifier"]
    if res.digest and ver.digest:
        if res.digest == ver.digest:
            checks.append(("identity diversity", FAIL,
                           f"researcher and verifier are the same weights (sha256 {res.digest[:16]}...)"))
        elif res.family and ver.family and res.family.casefold() == ver.family.casefold():
            checks.append(("identity diversity", FAIL,
                           f"different files but the same model family {res.family!r}"))
        elif not (res.family and ver.family):   # unknown lineage: a fine-tune of the same model is not diverse
            checks.append(("identity diversity", FAIL if strict else WARN,
                           "family is not set for both roles, so model lineage is unproven"))
        else:
            checks.append(("identity diversity", PASS,
                           f"different weights ({res.digest[:12]}... / {ver.digest[:12]}...)"))
    elif strict:
        checks.append(("identity diversity", FAIL, "weights hashes are unavailable, so diversity is unproven"))
    return IdentityReport(roles, checks)


def attach_identity(adapter: Any, identity: RoleIdentity) -> None:
    """Make the adapter's calls carry this identity in their saved MODEL_USAGE events."""
    if identity.digest:
        adapter.last_identity = identity.record()
