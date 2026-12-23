from __future__ import annotations

import hashlib
import io
import json
import socket
import tempfile
import unittest
from email.message import Message
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request

from neuron_workbench.cli import main
from neuron_workbench.config import AppConfig
from neuron_workbench.ingestion import (
    IngestionError, SafeRedirectHandler, StaticUrlFetcher, UrlPolicy, ingest_pasted_text,
    write_ingestion_sidecar,
)
from neuron_workbench.models import (
    AuditOutput, AuditResult, AuditStatus, Claim, Evidence, ResearchOutput,
)


def resolver_for(address: str):
    family = socket.AF_INET6 if ":" in address else socket.AF_INET

    def resolve(host, port, type):
        return [(family, socket.SOCK_STREAM, 6, "", (address, port or 80))]

    return resolve


class FakeResponse:
    def __init__(self, body: bytes, *, url="https://example.com/page",
                 content_type="text/plain", content_length=None, charset="utf-8"):
        self.body = body
        self.offset = 0
        self.read_bytes = 0
        self.url = url
        self.headers = Message()
        self.headers["Content-Type"] = f"{content_type}; charset={charset}"
        if content_length is not None:
            self.headers["Content-Length"] = str(content_length)

    def geturl(self):
        return self.url

    def read(self, size=-1):
        chunk = self.body[self.offset:self.offset + size]
        self.offset += len(chunk)
        self.read_bytes += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False


class FakeAdapter:
    def __init__(self, output):
        self.output = output
        self.calls = []

    def generate(self, system, user, response_model):
        self.calls.append((system, user, response_model))
        return self.output


class FakeOpener:
    def __init__(self, response):
        self.response = response

    def open(self, request, timeout):
        return self.response


def fetcher(response: FakeResponse, *, limit=2_000_000) -> StaticUrlFetcher:
    return StaticUrlFetcher(
        max_response_bytes=limit,
        policy=UrlPolicy(resolver_for("93.184.216.34")),
        opener_factory=lambda handler: FakeOpener(response),
    )


class IngestionTests(unittest.TestCase):
    def test_pasted_text_becomes_existing_source(self):
        ingested = ingest_pasted_text("A factual sentence.")
        self.assertEqual(ingested.source.source_id, "S001")
        self.assertEqual(ingested.source.content, "A factual sentence.")
        self.assertFalse(hasattr(ingested.source, "raw_content"))

    def test_static_text_url_becomes_existing_source(self):
        response = FakeResponse(b"Remote fact.")
        ingested = fetcher(response).fetch("https://example.com/page")
        self.assertEqual(ingested.source.content, "Remote fact.")
        self.assertEqual(ingested.source.provenance.url, "https://example.com/page")

    def test_credentials_are_rejected(self):
        policy = UrlPolicy(resolver_for("93.184.216.34"))
        with self.assertRaises(IngestionError):
            policy.validate("https://user:secret@example.com/")

    def test_private_ipv4_is_rejected(self):
        with self.assertRaises(IngestionError):
            UrlPolicy(resolver_for("192.168.1.10")).validate("https://example.com/")

    def test_private_ipv6_is_rejected(self):
        with self.assertRaises(IngestionError):
            UrlPolicy(resolver_for("fd00::1")).validate("https://example.com/")

    def test_dns_resolution_to_loopback_is_rejected(self):
        with self.assertRaises(IngestionError):
            UrlPolicy(resolver_for("127.0.0.1")).validate("https://public-name.example/")

    def test_redirect_to_private_target_is_rejected(self):
        handler = SafeRedirectHandler(UrlPolicy(resolver_for("10.0.0.1")))
        request = Request("https://example.com/")
        with self.assertRaises(IngestionError):
            handler.redirect_request(request, None, 302, "Found", {}, "http://internal.example/")

    def test_oversized_stream_is_rejected_before_full_buffering(self):
        response = FakeResponse(b"x" * 10_000)
        with self.assertRaises(IngestionError):
            fetcher(response, limit=100).fetch("https://example.com/page")
        self.assertEqual(response.read_bytes, 101)

    def test_declared_oversize_is_rejected_before_body_read(self):
        response = FakeResponse(b"x", content_length=10_000)
        with self.assertRaises(IngestionError):
            fetcher(response, limit=100).fetch("https://example.com/page")
        self.assertEqual(response.read_bytes, 0)

    def test_unsupported_content_type_is_rejected_before_body_read(self):
        response = FakeResponse(b"binary", content_type="application/octet-stream")
        with self.assertRaises(IngestionError):
            fetcher(response).fetch("https://example.com/page")
        self.assertEqual(response.read_bytes, 0)

    def test_html_extracts_visible_text_and_ignores_scripts(self):
        html = b"<html><head><title>Page</title><style>hidden</style></head><body><h1>Fact</h1><script>bad()</script><p>Visible text.</p></body></html>"
        ingested = fetcher(FakeResponse(html, content_type="text/html")).fetch("https://example.com/page")
        self.assertEqual(ingested.source.title, "Page")
        self.assertEqual(ingested.source.content, "Fact\nVisible text.")
        self.assertNotIn("bad", ingested.source.content)

    def test_raw_and_extracted_reality_are_preserved_with_hashes(self):
        raw = "<html><body><p>Visible.</p></body></html>"
        ingested = fetcher(FakeResponse(raw.encode(), content_type="text/html")).fetch(
            "https://example.com/page"
        )
        record = ingested.record
        self.assertEqual(record.raw_content, raw)
        self.assertEqual(record.extracted_content, "Visible.")
        self.assertEqual(record.raw_sha256, hashlib.sha256(raw.encode()).hexdigest())
        self.assertEqual(record.extracted_sha256, hashlib.sha256(b"Visible.").hexdigest())

    def test_sidecar_cannot_overwrite_existing_ingestion_evidence(self):
        ingested = ingest_pasted_text("Fact.")
        with tempfile.TemporaryDirectory() as temporary:
            run_path = Path(temporary)
            write_ingestion_sidecar(run_path, [ingested.record])
            with self.assertRaises(FileExistsError):
                write_ingestion_sidecar(run_path, [ingested.record])

    def test_mocked_ingestion_runs_researcher_verifier_and_writes_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "prompts").mkdir()
            (root / "prompts" / "researcher.md").write_text("research", encoding="utf-8")
            (root / "prompts" / "verifier.md").write_text("verify", encoding="utf-8")
            config = AppConfig.model_validate({
                "researcher": {
                    "provider": "llamacpp", "endpoint": "http://localhost:8080", "model": "qwen"
                },
                "verifier": {
                    "provider": "ollama", "endpoint": "http://localhost:11434", "model": "qwen"
                },
            })
            research = ResearchOutput(
                evidence=[Evidence(evidence_id="E001", source_id="S001", quotation="The sky is blue.")],
                claims=[Claim(
                    claim_id="C001", statement="The sky is blue.", source_ids=["S001"],
                    evidence_ids=["E001"], confidence=0.9,
                )],
            )
            audit = AuditOutput(results=[AuditResult(
                claim_id="C001", status=AuditStatus.PASS, rationale="Directly supported."
            )])
            researcher = FakeAdapter(research)
            verifier = FakeAdapter(audit)
            output = io.StringIO()
            with patch("neuron_workbench.cli.Path.cwd", return_value=root), \
                    patch("neuron_workbench.cli.load_config", return_value=config), \
                    patch("neuron_workbench.cli._adapter", side_effect=[researcher, verifier]), \
                    patch("sys.stdout", output):
                exit_code = main(["What is stated?", "--text", "The sky is blue."])

            self.assertEqual(exit_code, 0)
            run_id = output.getvalue().strip().split(": ", 1)[1]
            run_path = root / "runs" / run_id
            self.assertIn("C001 — PASS", (run_path / "final.md").read_text(encoding="utf-8"))
            ingestion = json.loads((run_path / "ingestion.json").read_text(encoding="utf-8"))
            self.assertEqual(ingestion[0]["raw_content"], "The sky is blue.")
            self.assertEqual(ingestion[0]["extracted_content"], "The sky is blue.")
            self.assertEqual(len(researcher.calls), 1)
            self.assertEqual(len(verifier.calls), 1)
            self.assertIn('"content":"The sky is blue."', researcher.calls[0][1])
            self.assertIn('"content":"The sky is blue."', verifier.calls[0][1])


if __name__ == "__main__":
    unittest.main()
