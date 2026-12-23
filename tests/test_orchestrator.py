import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from neuron_workbench.config import AppConfig
from neuron_workbench.adapters import AdapterError, AdapterUnavailable, LlamaCppAdapter, OllamaAdapter
from neuron_workbench.models import (
    AuditOutput, AuditResult, AuditStatus, Claim, Evidence, Provenance, ResearchOutput, Source
)
from neuron_workbench.orchestrator import Orchestrator


class FakeAdapter:
    def __init__(self, output):
        self.output = output
        self.calls = 0

    def generate(self, system, user, response_model):
        self.calls += 1
        if isinstance(self.output, Exception):
            raise self.output
        return self.output


class SequenceAdapter:
    """Each call returns the next item, or raises it when it is an exception."""
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0

    def generate(self, system, user, response_model):
        self.calls += 1
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return output


INVALID = "model returned invalid structured output: EOF while parsing a value at line 3"
VALID_AUDIT = AuditOutput.model_validate({"results": [{"claim_id": "C001", "status": "PASS", "rationale": "Supported."}]})


class FakeTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, method, url, payload, timeout):
        self.requests.append((method, url, payload, timeout))
        return self.responses.pop(0)


class OrchestratorTests(unittest.TestCase):
    def test_same_llamacpp_model_remains_two_separate_role_invocations(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "prompts").mkdir()
            (root / "prompts" / "researcher.md").write_text("RESEARCH ROLE", encoding="utf-8")
            (root / "prompts" / "verifier.md").write_text("ADVERSARIAL VERIFY ROLE", encoding="utf-8")
            model = "Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M"
            endpoint = "http://localhost:8080"
            config = AppConfig.model_validate({
                "researcher": {"provider": "llamacpp", "endpoint": endpoint, "model": model},
                "verifier": {"provider": "llamacpp", "endpoint": endpoint, "model": model},
            })
            research_json = json.dumps({
                "evidence": [{"evidence_id": "E001", "source_id": "S001", "quotation": "Fact."}],
                "claims": [{"claim_id": "C001", "statement": "Fact.", "source_ids": ["S001"],
                            "evidence_ids": ["E001"], "confidence": 0.9}],
            })
            audit_json = json.dumps({
                "results": [{"claim_id": "C001", "status": "PASS", "rationale": "Supported."}]
            })
            research_transport = FakeTransport([
                (200, {"status": "ok"}),
                (200, {"choices": [{"message": {"content": research_json}, "finish_reason": "stop"}]}),
            ])
            verifier_transport = FakeTransport([
                (200, {"status": "ok"}),
                (200, {"choices": [{"message": {"content": audit_json}, "finish_reason": "stop"}]}),
            ])
            researcher = LlamaCppAdapter(endpoint, model, 3, research_transport)
            verifier = LlamaCppAdapter(endpoint, model, 3, verifier_transport)
            source = Source(source_id="S001", title="S", content="Fact.",
                            provenance=Provenance(content_hash="x"))

            result = Orchestrator(root, config, researcher, verifier).run("Question", [source])

            self.assertEqual(result.status, "COMPLETED")
            research_request = research_transport.requests[1]
            verifier_request = verifier_transport.requests[1]
            self.assertEqual(research_request[1], verifier_request[1])
            self.assertEqual(research_request[2]["model"], verifier_request[2]["model"])
            self.assertEqual(research_request[2]["messages"][0]["content"], "RESEARCH ROLE")
            self.assertEqual(verifier_request[2]["messages"][0]["content"], "ADVERSARIAL VERIFY ROLE")
            self.assertNotEqual(
                research_request[2]["response_format"]["json_schema"]["name"],
                verifier_request[2]["response_format"]["json_schema"]["name"],
            )

    def test_real_adapter_parsing_flows_through_orchestrator_enforcement(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "prompts").mkdir()
            (root / "prompts" / "researcher.md").write_text("research", encoding="utf-8")
            (root / "prompts" / "verifier.md").write_text("verify", encoding="utf-8")
            config = AppConfig.model_validate({
                "researcher": {"provider": "llamacpp", "endpoint": "http://localhost:8080", "model": "qwen"},
                "verifier": {"provider": "ollama", "endpoint": "http://localhost:11434", "model": "qwen"},
            })
            research_json = json.dumps({
                "evidence": [{"evidence_id": "E001", "source_id": "S001", "quotation": "Fact."}],
                "claims": [{"claim_id": "C001", "statement": "Fact.", "source_ids": ["S001"],
                            "evidence_ids": ["E001"], "confidence": 0.9}],
            })
            audit_json = json.dumps({
                "results": [{"claim_id": "C001", "status": "PASS", "rationale": "Supported."}]
            })
            researcher = LlamaCppAdapter(
                "http://localhost:8080", "qwen", 3,
                FakeTransport([(200, {"status": "ok"}),
                               (200, {"choices": [{"message": {"content": research_json}, "finish_reason": "stop"}]})]),
            )
            verifier = OllamaAdapter(
                "http://localhost:11434", "qwen", 3,
                FakeTransport([(200, {"models": [{"name": "qwen"}]}),
                               (200, {"message": {"content": audit_json}, "done": True, "done_reason": "stop"})]),
            )
            source = Source(source_id="S001", title="S", content="Fact.",
                            provenance=Provenance(content_hash="x"))
            result = Orchestrator(root, config, researcher, verifier).run("Question", [source])
            self.assertEqual(result.status, "COMPLETED")

    def test_single_pass_saves_run_and_gates_memory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "prompts").mkdir()
            (root / "prompts" / "researcher.md").write_text("research", encoding="utf-8")
            (root / "prompts" / "verifier.md").write_text("verify", encoding="utf-8")
            config = AppConfig.model_validate({
                "researcher": {"provider": "llamacpp", "endpoint": "http://localhost:8080", "model": "qwen"},
                "verifier": {"provider": "ollama", "endpoint": "http://localhost:11434", "model": "qwen"},
                "paths": {"runs": "runs", "cache": "cache", "database": "data/memory.db"},
            })
            source = Source(source_id="S001", title="Source", content="The value is 42.",
                            provenance=Provenance(content_hash="untrusted-input-hash"))
            research = ResearchOutput(
                evidence=[Evidence(evidence_id="E001", source_id="S001", quotation="The value is 42.")],
                claims=[Claim(claim_id="C001", statement="The value is 42.", source_ids=["S001"],
                              evidence_ids=["E001"], confidence=0.9)],
            )
            audit = AuditOutput(results=[AuditResult(
                claim_id="C001", status=AuditStatus.PASS, rationale="Exact quotation supports it."
            )])
            result = Orchestrator(root, config, FakeAdapter(research), FakeAdapter(audit)).run(
                "What is the value?", [source], project="fixture", promote_memory=True
            )
            run_path = root / "runs" / result.run_id
            self.assertEqual(result.status, "COMPLETED")
            self.assertTrue((run_path / "audit.json").exists())
            self.assertFalse((root / "data" / "memory.db").exists())
            connection = sqlite3.connect(root / "data" / "pending.db")
            try:
                self.assertEqual(connection.execute("SELECT status FROM pending").fetchall(), [("PENDING",)])
            finally:
                connection.close()

    def test_two_papers_researched_before_either_is_verified_finish_like_single_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "prompts").mkdir()
            (root / "prompts" / "researcher.md").write_text("research", encoding="utf-8")
            (root / "prompts" / "verifier.md").write_text("verify", encoding="utf-8")
            config = AppConfig.model_validate({
                "researcher": {"provider": "llamacpp", "endpoint": "http://localhost:8080", "model": "qwen"},
                "verifier": {"provider": "ollama", "endpoint": "http://localhost:11434", "model": "llama"},
                "paths": {"runs": "runs", "cache": "cache", "database": "data/memory.db"},
            })
            source = Source(source_id="S001", title="Source", content="The value is 42.",
                            provenance=Provenance(content_hash="untrusted-input-hash"))
            research = ResearchOutput(
                evidence=[Evidence(evidence_id="E001", source_id="S001", quotation="The value is 42.")],
                claims=[Claim(claim_id="C001", statement="The value is 42.", source_ids=["S001"],
                              evidence_ids=["E001"], confidence=0.9)],
            )
            audit = AuditOutput(results=[AuditResult(
                claim_id="C001", status=AuditStatus.PASS, rationale="Exact quotation supports it."
            )])
            researcher, verifier = FakeAdapter(research), FakeAdapter(audit)
            orchestrator = Orchestrator(root, config, researcher, verifier)
            first = orchestrator.research("What is the value?", [source], queue_findings=True)
            second = orchestrator.research("What is the value?", [source], queue_findings=True)
            self.assertEqual((researcher.calls, verifier.calls), (2, 0))
            self.assertFalse((root / "runs" / first.run_id / "run.json").exists())   # not finished yet
            runs = [orchestrator.verify(first), orchestrator.verify(second)]
            self.assertEqual(verifier.calls, 2)
            for run in runs:
                self.assertEqual(run.status, "COMPLETED")
                run_path = root / "runs" / run.run_id
                events = [json.loads(line)["event"] for line in
                          (run_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertLess(events.index("CLAIM_CREATED"), events.index("CLAIM_VERIFIED"))
                self.assertEqual(events[-1], "RUN_COMPLETED")
                self.assertTrue((run_path / "audit.json").exists())
            connection = sqlite3.connect(root / "data" / "pending.db")
            try:
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM pending").fetchone(), (2,))
            finally:
                connection.close()

    def test_a_failed_verifier_half_marks_its_run_failed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "prompts").mkdir()
            (root / "prompts" / "researcher.md").write_text("research", encoding="utf-8")
            (root / "prompts" / "verifier.md").write_text("verify", encoding="utf-8")
            config = AppConfig.model_validate({
                "researcher": {"provider": "llamacpp", "endpoint": "http://localhost:8080", "model": "qwen"},
                "verifier": {"provider": "ollama", "endpoint": "http://localhost:11434", "model": "llama"},
                "paths": {"runs": "runs", "cache": "cache", "database": "data/memory.db"},
            })
            source = Source(source_id="S001", title="Source", content="The value is 42.",
                            provenance=Provenance(content_hash="untrusted-input-hash"))
            research = ResearchOutput(
                evidence=[Evidence(evidence_id="E001", source_id="S001", quotation="The value is 42.")],
                claims=[Claim(claim_id="C001", statement="The value is 42.", source_ids=["S001"],
                              evidence_ids=["E001"], confidence=0.9)],
            )
            orchestrator = Orchestrator(root, config, FakeAdapter(research),
                                        FakeAdapter(AdapterUnavailable("verifier down")))
            researched = orchestrator.research("What is the value?", [source], queue_findings=True)
            with self.assertRaises(AdapterUnavailable):
                orchestrator.verify(researched)
            run = json.loads((root / "runs" / researched.run_id / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(run["status"], "FAILED")

    def test_uncertain_sets_escalation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "prompts").mkdir()
            (root / "prompts" / "researcher.md").write_text("research", encoding="utf-8")
            (root / "prompts" / "verifier.md").write_text("verify", encoding="utf-8")
            config = AppConfig.model_validate({
                "researcher": {"provider": "llamacpp", "endpoint": "http://localhost:8080", "model": "x"},
                "verifier": {"provider": "ollama", "endpoint": "http://localhost:11434", "model": "x"},
            })
            source = Source(source_id="S001", title="S", content="Ambiguous.",
                            provenance=Provenance(content_hash="x"))
            research = ResearchOutput(
                evidence=[Evidence(evidence_id="E001", source_id="S001", quotation="Ambiguous.")],
                claims=[Claim(claim_id="C001", statement="Maybe", source_ids=["S001"],
                              evidence_ids=["E001"], confidence=0.4)],
            )
            audit = AuditOutput(results=[AuditResult(
                claim_id="C001", status=AuditStatus.UNCERTAIN, rationale="Insufficient."
            )])
            result = Orchestrator(root, config, FakeAdapter(research), FakeAdapter(audit)).run(
                "Is it certain?", [source]
            )
            reasons = {reason.value for reason in result.escalation.reasons}
            self.assertIn("VERIFIER_UNCERTAIN", reasons)
            self.assertIn("LOW_CONFIDENCE", reasons)
            self.assertIn("BUDGET_EXHAUSTED", reasons)
            self.assertFalse((root / "data" / "neuron.db").exists())
            run_path = root / "runs" / result.run_id
            saved_audit = json.loads((run_path / "audit.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_audit["results"][0]["status"], "UNCERTAIN")

    def test_fail_is_preserved_and_not_promoted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "prompts").mkdir()
            (root / "prompts" / "researcher.md").write_text("research", encoding="utf-8")
            (root / "prompts" / "verifier.md").write_text("verify", encoding="utf-8")
            config = AppConfig.model_validate({
                "researcher": {"provider": "llamacpp", "endpoint": "http://localhost:8080", "model": "x"},
                "verifier": {"provider": "ollama", "endpoint": "http://localhost:11434", "model": "x"},
            })
            source = Source(source_id="S001", title="S", content="Contradicted.",
                            provenance=Provenance(content_hash="x"))
            research = ResearchOutput(
                evidence=[Evidence(evidence_id="E001", source_id="S001", quotation="Contradicted.")],
                claims=[Claim(claim_id="C001", statement="Claim", source_ids=["S001"],
                              evidence_ids=["E001"], confidence=0.8)],
            )
            audit = AuditOutput(results=[AuditResult(
                claim_id="C001", status=AuditStatus.FAIL, rationale="Evidence contradicts it."
            )])
            result = Orchestrator(root, config, FakeAdapter(research), FakeAdapter(audit)).run(
                "Is it true?", [source], promote_memory=True
            )
            saved = json.loads((root / "runs" / result.run_id / "audit.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["results"][0]["status"], "FAIL")
            database = root / "data" / "pending.db"
            connection = sqlite3.connect(database)
            try:
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM pending").fetchone()[0], 0)
            finally:
                connection.close()

    def test_malformed_response_is_not_retried_and_failure_is_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "prompts").mkdir()
            (root / "prompts" / "researcher.md").write_text("research", encoding="utf-8")
            (root / "prompts" / "verifier.md").write_text("verify", encoding="utf-8")
            config = AppConfig.model_validate({
                "researcher": {"provider": "llamacpp", "endpoint": "http://localhost:8080", "model": "x"},
                "verifier": {"provider": "ollama", "endpoint": "http://localhost:11434", "model": "x"},
            })
            source = Source(source_id="S001", title="S", content="Data",
                            provenance=Provenance(content_hash="x"))
            broken = FakeAdapter(AdapterError("malformed model response with TOP_SECRET"))
            with self.assertRaises(AdapterError) as caught:
                Orchestrator(root, config, broken, FakeAdapter(None)).run("Question", [source])
            self.assertEqual(broken.calls, 1)
            run_path = next((root / "runs").iterdir())
            self.assertEqual(caught.exception.run_id, run_path.name)   # the ledger links the failed read to it
            failed = json.loads((run_path / "run.json").read_text(encoding="utf-8"))
            events = (run_path / "events.jsonl").read_text(encoding="utf-8")
            self.assertEqual(failed["status"], "FAILED")
            self.assertIn("TOOL_FAILURE", failed["escalation"]["reasons"])
            self.assertIn('"event": "ERROR"', events)
            self.assertNotIn("TOP_SECRET", events)

    def test_endpoint_failure_is_bounded_and_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "prompts").mkdir()
            (root / "prompts" / "researcher.md").write_text("research", encoding="utf-8")
            (root / "prompts" / "verifier.md").write_text("verify", encoding="utf-8")
            config = AppConfig.model_validate({
                "researcher": {"provider": "llamacpp", "endpoint": "http://localhost:8080", "model": "x"},
                "verifier": {"provider": "ollama", "endpoint": "http://localhost:11434", "model": "x"},
            })
            source = Source(source_id="S001", title="S", content="Data",
                            provenance=Provenance(content_hash="x"))
            offline = FakeAdapter(AdapterUnavailable("endpoint offline"))
            with self.assertRaises(AdapterUnavailable):
                Orchestrator(root, config, offline, FakeAdapter(None)).run("Question", [source])
            self.assertEqual(offline.calls, 1)
            failed = json.loads((next((root / "runs").iterdir()) / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(failed["status"], "FAILED")
            self.assertEqual(failed["error"], "endpoint offline")

    def _verifier_case(self, verifier_outputs, *, split=False):
        """Runs one paper against the given verifier replies; returns (root, verifier, error)."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / "prompts").mkdir()
        (root / "prompts" / "researcher.md").write_text("research", encoding="utf-8")
        (root / "prompts" / "verifier.md").write_text("verify", encoding="utf-8")
        config = AppConfig.model_validate({
            "researcher": {"provider": "llamacpp", "endpoint": "http://localhost:8080", "model": "x"},
            "verifier": {"provider": "ollama", "endpoint": "http://localhost:11434", "model": "x"},
        })
        source = Source(source_id="S001", title="S", content="Fact.", provenance=Provenance(content_hash="x"))
        research = ResearchOutput.model_validate({
            "evidence": [{"evidence_id": "E001", "source_id": "S001", "quotation": "Fact."}],
            "claims": [{"claim_id": "C001", "statement": "Fact.", "source_ids": ["S001"],
                        "evidence_ids": ["E001"], "confidence": 0.9}],
        })
        verifier = SequenceAdapter(verifier_outputs)
        orchestrator = Orchestrator(root, config, FakeAdapter(research), verifier)
        error = None
        try:
            if split:   # the batched path: research now, verify later
                orchestrator.verify(orchestrator.research("Question", [source]))
            else:
                orchestrator.run("Question", [source])
        except AdapterError as raised:
            error = raised
        return root, verifier, error

    @staticmethod
    def _events(root):
        run_path = next((root / "runs").iterdir())
        return [json.loads(line) for line in (run_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]

    @staticmethod
    def _run_status(root):
        return json.loads((next((root / "runs").iterdir()) / "run.json").read_text(encoding="utf-8"))

    def test_invalid_verifier_reply_is_retried_once_and_run_completes(self):
        root, verifier, error = self._verifier_case([AdapterError(INVALID), VALID_AUDIT])
        self.assertIsNone(error)
        self.assertEqual(self._run_status(root)["status"], "COMPLETED")
        self.assertEqual(verifier.calls, 2)
        events = self._events(root)
        retries = [e for e in events if e["event"] == "RETRY"]
        self.assertEqual(len(retries), 1)
        self.assertEqual((retries[0]["role"], retries[0]["attempt"]), ("verifier", 2))
        usage = [e for e in events if e["event"] == "MODEL_USAGE" and e["role"] == "verifier"]
        self.assertEqual([e["status"] for e in usage], ["FAILED", "COMPLETED"])

    def test_verifier_invalid_twice_fails_run_as_before(self):
        root, verifier, error = self._verifier_case([AdapterError(INVALID), AdapterError(INVALID)])
        self.assertIsNotNone(error)
        self.assertEqual(verifier.calls, 2)
        failed = self._run_status(root)
        self.assertEqual(failed["status"], "FAILED")
        self.assertIn("TOOL_FAILURE", failed["escalation"]["reasons"])
        self.assertEqual(len([e for e in self._events(root) if e["event"] == "RETRY"]), 1)

    def test_verifier_http_error_is_not_retried(self):
        root, verifier, error = self._verifier_case([AdapterError("Ollama request failed with HTTP 500"), VALID_AUDIT])
        self.assertIsNotNone(error)
        self.assertEqual(verifier.calls, 1)
        self.assertEqual(self._run_status(root)["status"], "FAILED")
        self.assertEqual(len([e for e in self._events(root) if e["event"] == "RETRY"]), 0)

    def test_unfinished_verifier_reply_is_retried_once(self):
        cut = AdapterError("Ollama returned an incomplete response (stop reason not reported, 2 output characters); "
                           "partial output is not accepted")
        root, verifier, error = self._verifier_case([cut, VALID_AUDIT])
        self.assertIsNone(error)
        self.assertEqual(verifier.calls, 2)
        self.assertEqual(self._run_status(root)["status"], "COMPLETED")
        self.assertEqual(len([e for e in self._events(root) if e["event"] == "RETRY"]), 1)

    def test_verifier_length_limit_is_not_retried(self):
        root, verifier, error = self._verifier_case(
            [AdapterError("model reached output-token limit; partial output is not accepted"), VALID_AUDIT])
        self.assertIsNotNone(error)
        self.assertEqual(verifier.calls, 1)

    def test_batched_verify_path_retries_invalid_reply_once(self):
        root, verifier, error = self._verifier_case([AdapterError(INVALID), VALID_AUDIT], split=True)
        self.assertIsNone(error)
        self.assertEqual(self._run_status(root)["status"], "COMPLETED")
        self.assertEqual(verifier.calls, 2)
        self.assertEqual(len([e for e in self._events(root) if e["event"] == "RETRY"]), 1)


if __name__ == "__main__":
    unittest.main()
