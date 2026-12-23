import json
from pathlib import Path
import tempfile
import unittest

from neuron_workbench.adapters import AdapterError, LlamaCppAdapter
from neuron_workbench.adapters.base import generation_usage
from neuron_workbench.config import AppConfig
from neuron_workbench.models import AuditOutput, Provenance, Source
from neuron_workbench.orchestrator import Orchestrator
from neuron_workbench.sentence_evidence import METHOD
from neuron_workbench.sentence_pipeline import (SentenceResearch, SentenceResearchWithPriors,
                                               indexes_for, resolve_research)


TEXT = "In 100 trials accuracy was 81.2%. The small sample limits generalization."
RESULT = {
    "evidence": [{"evidence_id": "E1", "source_id": "paper", "sentence_ids": ["s1", "s2"]}],
    "claims": [{"claim_id": "C1", "statement": TEXT, "source_ids": ["paper"],
                "evidence_ids": ["E1"], "confidence": 0.8}],
}


class CapturingAdapter:
    def __init__(self, payload):
        self.payload, self.calls = payload, []

    def generate(self, system, user, response_model):
        self.calls.append((system, user, response_model))
        self.last_completion = json.dumps(self.payload)
        # Synthetic fixture metrics; these are not measured inference counts.
        self.last_usage = generation_usage(10, 5, len(self.last_completion), total_tokens=15,
                                           provider_call_id="fixture", stop_reason="stop")
        return response_model.model_validate(self.payload)


class SentencePipelineTests(unittest.TestCase):
    def test_retry_preserves_both_verifier_completions_and_distinct_calls(self):
        root, config, researcher, _, source = self.fixture()
        raw = '{"results": ['
        valid = json.dumps({"results": [{"claim_id": "C1", "status": "PASS", "rationale": "Fixture"}]})
        replies = iter((raw, valid))
        calls = []

        def transport(method, url, payload, timeout):
            if url.endswith("/health"):
                return 200, {"status": "ok"}
            calls.append(payload)
            return 200, {"id": f"fixture-{len(calls)}", "choices": [{"message": {"content": next(replies)},
                         "finish_reason": "stop"}], "usage": {"prompt_tokens": 20, "completion_tokens": 5,
                         "total_tokens": 25}}

        verifier = LlamaCppAdapter("http://127.0.0.1:8081", "fixture", 1, transport=transport)
        run = Orchestrator(root, config, researcher, verifier).run("Result?", [source])
        folder = root / "runs" / run.run_id
        outputs = [json.loads(p.read_text()) for p in folder.glob("call-*-completion.json")]
        verifier_outputs = [p for p in outputs if p["role"] == "verifier"]
        self.assertEqual({p["completion"] for p in verifier_outputs}, {raw, valid})
        self.assertEqual({p["status"] for p in verifier_outputs}, {"FAILED", "COMPLETED"})
        events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
        usage = [e for e in events if e["event"] == "MODEL_USAGE"]
        self.assertEqual(len(usage), 3)
        self.assertEqual(len({e["call_id"] for e in usage}), 3)
        self.assertEqual([e["total_tokens"] for e in usage], [15, 25, 25])
        self.assertEqual(len(calls), 2)

    def fixture(self, payload=RESULT):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "prompts").mkdir()
        for role in ("researcher", "verifier"):
            (root / "prompts" / f"{role}.md").write_text(role, encoding="utf-8")
        endpoint = {"provider": "llamacpp", "endpoint": "http://127.0.0.1:8080", "model": "fixture"}
        config = AppConfig(researcher=endpoint, verifier=endpoint, sentence_citations=True)
        researcher = CapturingAdapter(payload)
        verifier = CapturingAdapter({"results": [{"claim_id": "C1", "status": "PASS", "rationale": "Fixture"}]})
        source = Source(source_id="paper", title="Trial", content=TEXT, provenance=Provenance(content_hash="x"))
        return root, config, researcher, verifier, source

    def test_resolves_exact_quotes_and_verifier_sees_complete_source(self):
        root, config, researcher, verifier, source = self.fixture()
        run = Orchestrator(root, config, researcher, verifier).run("What was measured?", [source])
        folder = root / "runs" / run.run_id
        evidence = json.loads((folder / "evidence.json").read_text())
        self.assertEqual(evidence[0]["quotation"], TEXT)
        indexes = json.loads((folder / "sentence_index.json").read_text())
        self.assertEqual(indexes[0]["method"], METHOD)
        self.assertEqual(indexes[0]["sentences"][1]["text"], "The small sample limits generalization.")
        self.assertTrue((folder / "sentence_research.json").is_file())
        self.assertEqual(len(researcher.calls), 1)
        self.assertEqual(len(verifier.calls), 1)
        self.assertIs(researcher.calls[0][2], SentenceResearch)
        verifier_text = verifier.calls[0][1]
        self.assertIn(TEXT, verifier_text)
        self.assertNotIn("sentence_ids", verifier_text)
        self.assertIn('"quotation"', verifier_text)
        self.assertFalse((root / "data" / "neuron.db").exists())
        self.assertEqual(len(list(folder.glob("call-*-request.json"))), 2)
        completions = [json.loads(p.read_text())["completion"] for p in folder.glob("call-*-completion.json")]
        self.assertIn(json.dumps(RESULT), completions)

    def test_old_v1_run_artifacts_are_left_alone_and_never_reinterpreted(self):
        # Run folders are write-once and per run; a run's IDs are resolved only against the
        # index built in that same run. A v1 folder from before the bump is history: a new run
        # beside it must work, and the old file must stay byte-identical.
        root, config, researcher, verifier, source = self.fixture()
        old = root / "runs" / "RUN-OLD-v1"
        old.mkdir(parents=True)
        v1_record = json.dumps([{"source_id": "paper", "method": "sentence-spans-v1",
                                 "sentences": [{"sentence_id": "s1"}]}])
        (old / "sentence_index.json").write_text(v1_record, encoding="utf-8")
        run = Orchestrator(root, config, researcher, verifier).run("What was measured?", [source])
        self.assertEqual(run.status, "COMPLETED")
        self.assertEqual((old / "sentence_index.json").read_text(encoding="utf-8"), v1_record)
        new = json.loads((root / "runs" / run.run_id / "sentence_index.json").read_text())
        self.assertEqual(new[0]["method"], METHOD)
        self.assertEqual(METHOD, "sentence-spans-v2")

    def test_invalid_ids_preserve_output_and_fail_before_verifier(self):
        for ids in (["s999"], ["s2", "s1"], ["s1", "s1"]):
            with self.subTest(ids=ids):
                payload = json.loads(json.dumps(RESULT))
                payload["evidence"][0]["sentence_ids"] = ids
                root, config, researcher, verifier, source = self.fixture(payload)
                with self.assertRaises(ValueError):
                    Orchestrator(root, config, researcher, verifier).run("Result?", [source])
                folder = next((root / "runs").iterdir())
                self.assertEqual(json.loads((folder / "run.json").read_text())["status"], "FAILED")
                self.assertEqual(json.loads((folder / "sentence_research.json").read_text()),
                                 SentenceResearch.model_validate(payload).model_dump(mode="json"))
                completion = next(p for p in folder.glob("call-*-completion.json"))
                self.assertEqual(json.loads(completion.read_text())["completion"], json.dumps(payload))
                self.assertEqual(verifier.calls, [])

    def test_nonconsecutive_selection_cannot_invent_one_quote(self):
        source = Source(source_id="paper", title="T", content="First fact. Qualifier here. Last fact.",
                        provenance=Provenance(content_hash="x"))
        payload = json.loads(json.dumps(RESULT))
        payload["evidence"][0]["sentence_ids"] = ["s1", "s3"]
        with self.assertRaises(ValueError):
            resolve_research(SentenceResearch.model_validate(payload), indexes_for([source]))

    def test_prior_relations_survive_resolution_for_existing_filter(self):
        _, _, _, _, source = self.fixture()
        payload = json.loads(json.dumps(RESULT))
        payload["claims"][0]["prior_relations"] = [{"memory_id": "M1", "relation": "extends"}]
        output = resolve_research(SentenceResearchWithPriors.model_validate(payload), indexes_for([source]))
        plain, kept, dropped = output.split({"M1"})
        self.assertEqual(plain.evidence[0].quotation, TEXT)
        self.assertEqual(kept, [{"claim_id": "C1", "memory_id": "M1", "relation": "extends"}])
        self.assertEqual(dropped, [])

    def test_focused_mode_is_rejected_before_any_call(self):
        root, config, researcher, verifier, source = self.fixture()
        with self.assertRaises(ValueError):
            Orchestrator(root, config, researcher, verifier).run("Result?", [source], focused_evidence=True)
        self.assertFalse((root / "runs").exists())
        self.assertEqual(researcher.calls, [])

    def test_legacy_quotation_output_still_works_when_disabled(self):
        payload = json.loads(json.dumps(RESULT))
        payload["evidence"][0] = {"evidence_id": "E1", "source_id": "paper", "quotation": TEXT}
        root, config, researcher, verifier, source = self.fixture(payload)
        config.sentence_citations = False
        run = Orchestrator(root, config, researcher, verifier).run("Result?", [source])
        self.assertFalse((root / "runs" / run.run_id / "sentence_index.json").exists())

    def test_zero_retry_limit_preserves_malformed_raw_verifier_reply(self):
        root, config, researcher, _, source = self.fixture()
        config.limits.max_verifier_retries = 0
        calls = []
        raw = '{"results": ['

        def transport(method, url, payload, timeout):
            if url.endswith("/health"):
                return 200, {"status": "ok"}
            calls.append(payload)
            return 200, {"id": "fixture-v", "choices": [{"message": {"content": raw}, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}}

        verifier = LlamaCppAdapter("http://127.0.0.1:8081", "fixture", 1, transport=transport)
        with self.assertRaises(AdapterError):
            Orchestrator(root, config, researcher, verifier).run("Result?", [source])
        folder = next((root / "runs").iterdir())
        outputs = [json.loads(p.read_text()) for p in folder.glob("call-*-completion.json")]
        self.assertEqual([p["completion"] for p in outputs if p["role"] == "verifier"], [raw])
        self.assertEqual(len(calls), 1)
        events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
        self.assertFalse(any(e["event"] == "RETRY" for e in events))
        usage = [e for e in events if e["event"] == "MODEL_USAGE" and e["role"] == "verifier"]
        self.assertEqual(usage[0]["total_tokens"], 25)
