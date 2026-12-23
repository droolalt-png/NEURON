from __future__ import annotations

import hashlib
import ipaddress
import json
import socket
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Protocol
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .models import Provenance, Source


DEFAULT_TIMEOUT_SECONDS = 15.0
DEFAULT_MAX_RESPONSE_BYTES = 2_000_000
READ_CHUNK_BYTES = 65_536


class IngestionError(ValueError):
    pass


@dataclass(frozen=True)
class IngestionRecord:
    source_id: str
    method: str
    requested_url: str | None
    final_url: str | None
    retrieved_at: str
    raw_sha256: str
    raw_content: str
    extracted_sha256: str
    extracted_content: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class IngestedSource:
    source: Source
    record: IngestionRecord


class _Response(Protocol):
    headers: object

    def geturl(self) -> str: ...
    def read(self, size: int = -1) -> bytes: ...
    def __enter__(self): ...
    def __exit__(self, exc_type, exc_value, traceback): ...


Resolver = Callable[..., list[tuple]]
OpenerFactory = Callable[[HTTPRedirectHandler], object]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _direct_opener(redirect_handler: HTTPRedirectHandler):
    return build_opener(ProxyHandler({}), redirect_handler)


class UrlPolicy:
    def __init__(self, resolver: Resolver = socket.getaddrinfo):
        self.resolver = resolver

    def validate(self, url: str) -> None:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            raise IngestionError("source URL must use HTTP or HTTPS")
        if parsed.username or parsed.password:
            raise IngestionError("source URL must not contain credentials")
        if not parsed.hostname:
            raise IngestionError("source URL must contain a hostname")
        try:
            addresses = self.resolver(parsed.hostname, parsed.port, type=socket.SOCK_STREAM)
        except (OSError, ValueError) as error:
            raise IngestionError(f"source hostname could not be resolved: {parsed.hostname}") from error
        if not addresses:
            raise IngestionError(f"source hostname returned no addresses: {parsed.hostname}")
        for address in addresses:
            candidate = ipaddress.ip_address(address[4][0].split("%", 1)[0])
            if not candidate.is_global:
                raise IngestionError(f"source URL resolved to a non-public address: {candidate}")


class SafeRedirectHandler(HTTPRedirectHandler):
    def __init__(self, policy: UrlPolicy):
        super().__init__()
        self.policy = policy

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.policy.validate(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class StaticUrlFetcher:
    def __init__(self, *, timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
                 max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
                 policy: UrlPolicy | None = None,
                 opener_factory: OpenerFactory = _direct_opener):
        if timeout_seconds <= 0 or max_response_bytes <= 0:
            raise ValueError("timeout and response-size limit must be positive")
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes
        self.policy = policy or UrlPolicy()
        self.opener_factory = opener_factory

    def fetch(self, url: str) -> IngestedSource:
        self.policy.validate(url)
        opener = self.opener_factory(SafeRedirectHandler(self.policy))
        request = Request(url, headers={"User-Agent": "NeuronWorkbench/0.1"}, method="GET")
        retrieved_at = datetime.now(timezone.utc).isoformat()
        try:
            with opener.open(request, timeout=self.timeout_seconds) as response:
                final_url = response.geturl()
                self.policy.validate(final_url)
                content_type = response.headers.get_content_type().lower()
                if content_type not in {"text/plain", "text/html"}:
                    raise IngestionError(f"unsupported source content type: {content_type}")
                declared_length = response.headers.get("Content-Length")
                if declared_length is not None and int(declared_length) > self.max_response_bytes:
                    raise IngestionError("source exceeds maximum response size")
                raw_bytes = self._read_bounded(response)
                charset = response.headers.get_content_charset() or "utf-8"
        except IngestionError:
            raise
        except (OSError, UnicodeError, ValueError) as error:
            raise IngestionError(f"source retrieval failed: {error}") from error

        try:
            raw_content = raw_bytes.decode(charset)
        except LookupError as error:
            raise IngestionError(f"unknown source character encoding: {charset}") from error
        except UnicodeDecodeError as error:
            raise IngestionError(f"source is not valid {charset} text") from error
        if content_type == "text/html":
            parser = _VisibleTextParser()
            parser.feed(raw_content)
            extracted_content = parser.visible_text()
            title = parser.page_title() or final_url
        else:
            extracted_content = raw_content
            title = final_url
        if not extracted_content.strip():
            raise IngestionError("source contains no visible text")

        source = Source(
            source_id="S001",
            title=title,
            content=extracted_content,
            provenance=Provenance(
                url=final_url,
                source_title=title,
                retrieved_at=retrieved_at,
                content_hash=_sha256(extracted_content.encode("utf-8")),
            ),
        )
        record = IngestionRecord(
            source_id=source.source_id,
            method="static_url",
            requested_url=url,
            final_url=final_url,
            retrieved_at=retrieved_at,
            raw_sha256=_sha256(raw_bytes),
            raw_content=raw_content,
            extracted_sha256=_sha256(extracted_content.encode("utf-8")),
            extracted_content=extracted_content,
        )
        return IngestedSource(source, record)

    def _read_bounded(self, response: _Response) -> bytes:
        body = bytearray()
        while True:
            remaining = self.max_response_bytes - len(body)
            chunk = response.read(min(READ_CHUNK_BYTES, remaining + 1))
            if not chunk:
                return bytes(body)
            body.extend(chunk)
            if len(body) > self.max_response_bytes:
                raise IngestionError("source exceeds maximum response size")


class _VisibleTextParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        # Only the hidden element's own tag is counted: a void (<img>, <link>) or unclosed
        # (<p>) tag inside it has no end tag and must not hide the rest of the page.
        self._ignored_tag: str | None = None
        self._ignored_depth = 0
        self._in_title = False
        self._text: list[str] = []
        self._title: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if self._ignored_depth:
            if tag == self._ignored_tag:
                self._ignored_depth += 1
        elif tag in {"script", "style", "noscript", "template"}:
            self._ignored_tag, self._ignored_depth = tag, 1
        elif tag == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        if self._ignored_depth:
            if tag == self._ignored_tag:
                self._ignored_depth -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._ignored_depth:
            return
        if self._in_title:
            self._title.append(data)
        else:
            self._text.append(data)

    def visible_text(self) -> str:
        return "\n".join(part.strip() for part in self._text if part.strip())

    def page_title(self) -> str:
        return " ".join(part.strip() for part in self._title if part.strip())


def ingest_pasted_text(text: str) -> IngestedSource:
    if not text.strip():
        raise IngestionError("pasted source text must not be empty")
    encoded = text.encode("utf-8")
    retrieved_at = datetime.now(timezone.utc).isoformat()
    source = Source(
        source_id="S001",
        title="Pasted text",
        content=text,
        provenance=Provenance(
            source_title="Pasted text",
            retrieved_at=retrieved_at,
            content_hash=_sha256(encoded),
        ),
    )
    record = IngestionRecord(
        source_id=source.source_id,
        method="pasted_text",
        requested_url=None,
        final_url=None,
        retrieved_at=retrieved_at,
        raw_sha256=_sha256(encoded),
        raw_content=text,
        extracted_sha256=_sha256(encoded),
        extracted_content=text,
    )
    return IngestedSource(source, record)


def write_ingestion_sidecar(run_path: Path, records: list[IngestionRecord]) -> Path:
    destination = run_path / "ingestion.json"
    with destination.open("x", encoding="utf-8") as handle:
        json.dump([record.to_dict() for record in records], handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return destination
