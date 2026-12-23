"""Locked tests for card E1: fail claims that name a model, dataset or method the source never mentions.

On the F1 planted-error bench (2026-11-04) the 8B checker caught only 32% of claims whose model or dataset
name had been swapped for one from another paper. The swapped name is usually absent from the source, which
plain text search can see without a model call. One switch, entity_gate, off by default.
"""
import json
import tempfile
import unittest

from pydantic import ValidationError

from neuron_workbench.config import AppConfig
from neuron_workbench.finding_quality import ENTITY_RATIONALE, claim_entities, unseen_entities
from neuron_workbench.models import AuditOutput, AuditResult, AuditStatus, Claim, Evidence, ResearchOutput
from neuron_workbench.orchestrator import Orchestrator
from test_orchestrator import FakeAdapter
from test_result_gate import setup_run, source

TEXT = ("We fine-tune Llama-3-8B with LoRA and evaluate on GSM8K and MATH. "
        "Accuracy on GSM8K rises from 61.2% to 74.5%, beating GPT-4o-mini.")


class EntityTests(unittest.TestCase):
    def test_claim_entities(self):
        self.assertEqual(claim_entities("Llama-3-8B with LoRA beats GPT-4o-mini on GSM8K."),
                         ["Llama-3-8B", "LoRA", "GPT-4o-mini", "GSM8K"])
        self.assertEqual(claim_entities("Accuracy rose from 61% to 74%."), [])
        self.assertEqual(claim_entities("LoRA and LoRA again."), ["LoRA"])   # unique, first-seen order

    def test_seen_entities_pass(self):
        self.assertEqual(unseen_entities("LoRA lifts GSM8K accuracy to 74.5%.", [TEXT]), [])

    def test_case_and_dash_insensitive(self):
        self.assertEqual(unseen_entities("LLAMA-3-8B improves on gsm8k.", [TEXT]), [])
        self.assertEqual(unseen_entities("Llama-3-8B improves.", ["We tune Llama\u20113\u20118B."]), [])   # non-breaking hyphen in source

    def test_swapped_entity_is_unseen(self):
        self.assertEqual(unseen_entities("LoRA lifts MMLU accuracy to 74.5%.", [TEXT]), ["MMLU"])
        self.assertEqual(unseen_entities("Qwen2.5-7B beats GPT-4o-mini on SVAMP.", [TEXT]), ["Qwen2.5-7B", "SVAMP"])

    def test_any_source_counts(self):
        self.assertEqual(unseen_entities("MMLU rises.", ["nothing here", "Results on MMLU."]), [])

    def test_no_entities_or_no_text(self):
        self.assertEqual(unseen_entities("Accuracy rose from 61% to 74%.", [TEXT]), [])
        self.assertEqual(unseen_entities("MMLU rises.", []), ["MMLU"])


class ConfigTests(unittest.TestCase):
    def test_switch_off_and_strict(self):
        endpoint = {'provider': 'llamacpp', 'endpoint': 'http://localhost:8080', 'model': 'qwen'}
        self.assertIs(AppConfig(researcher=endpoint, verifier=endpoint).entity_gate, False)
        with self.assertRaises(ValidationError):
            AppConfig(researcher=endpoint, verifier=endpoint, entity_gate='yes')


GOOD = 'Accuracy on GSM8K rises from 61.2% to 74.5%'
RESEARCH = ResearchOutput(
    evidence=[Evidence(evidence_id='E001', source_id='S1', quotation=GOOD)],
    claims=[Claim(claim_id='C001', statement='Accuracy on MMLU rises from 61.2% to 74.5%.',
                  source_ids=['S1'], evidence_ids=['E001'], confidence=0.85),
            Claim(claim_id='C002', statement='Accuracy on GSM8K rises from 61.2% to 74.5%.',
                  source_ids=['S1'], evidence_ids=['E001'], confidence=0.85)])
BOTH_PASS = AuditOutput(results=[AuditResult(claim_id=c, status=AuditStatus.PASS, rationale='Stated.')
                                 for c in ('C001', 'C002')])
ONLY_C002 = AuditOutput(results=[AuditResult(claim_id='C002', status=AuditStatus.PASS, rationale='Stated.')])


class GateTests(unittest.TestCase):
    def run_once(self, temporary, research, verifier_output, **switches):
        root, config = setup_run(temporary, **switches)
        verifier = FakeAdapter(verifier_output)
        run = Orchestrator(root, config, FakeAdapter(research), verifier).run('Q', [source(TEXT)],
                                                                               queue_findings=True)
        folder = root / 'runs' / run.run_id
        audit = json.loads((folder / 'audit.json').read_text())['results']
        events = [json.loads(line) for line in (folder / 'events.jsonl').read_text().splitlines()]
        return run, verifier, audit, events

    def test_off_changes_nothing(self):
        with tempfile.TemporaryDirectory() as t:
            run, verifier, audit, events = self.run_once(t, RESEARCH, BOTH_PASS)
            self.assertEqual(verifier.calls, 1)
            self.assertNotIn('CLAIM_FAILED_UNCHECKED', [e['event'] for e in events])

    def test_unseen_entity_fails_without_the_verifier(self):
        with tempfile.TemporaryDirectory() as t:
            run, verifier, audit, events = self.run_once(t, RESEARCH, ONLY_C002, entity_gate=True)
            self.assertEqual(verifier.calls, 1)
            self.assertEqual([r['claim_id'] for r in audit], ['C001', 'C002'])
            self.assertEqual(audit[0]['status'], 'FAIL')
            self.assertEqual(audit[0]['rationale'], ENTITY_RATIONALE.format(names='MMLU'))
            self.assertEqual(audit[1]['status'], 'PASS')
            unchecked = [e for e in events if e['event'] == 'CLAIM_FAILED_UNCHECKED']
            self.assertEqual([(e['claim_id'], e['reason']) for e in unchecked], [('C001', 'entity not in source')])
            self.assertEqual(run.status, 'COMPLETED')

    def test_only_unseen_skips_the_call(self):
        only = RESEARCH.model_copy(update={'claims': RESEARCH.claims[:1]})
        with tempfile.TemporaryDirectory() as t:
            run, verifier, audit, events = self.run_once(t, only, None, entity_gate=True)
            self.assertEqual(verifier.calls, 0)
            self.assertEqual([r['status'] for r in audit], ['FAIL'])
            self.assertIn('VERIFIER_SKIPPED', [e['event'] for e in events])

    def test_works_with_result_gate(self):
        with tempfile.TemporaryDirectory() as t:
            run, verifier, audit, events = self.run_once(t, RESEARCH, ONLY_C002, entity_gate=True, result_gate=True)
            self.assertEqual([r['status'] for r in audit], ['FAIL', 'PASS'])


if __name__ == '__main__':
    unittest.main()
