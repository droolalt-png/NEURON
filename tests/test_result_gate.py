"""Locked tests for card R1: fail claims whose evidence is background, not a result the source measured.

On the labelled checker set (2026-11-03), every checker, the 8B included, passed about 4 of 5 real bad
claims. Their quotes were someone else's result ("Prior studies have shown ..."), the authors' argument
("we argue ...", "lay the conceptual foundations") or a setup with no outcome ("is then evaluated on ...").
There are two switches, both off by default:
* result_gate: plain pattern matching on the cited quotations; a claim whose every quotation is background
  fails before the verifier sees it (no model call, like goal_statement).
* result_rule_prompt: one more FAIL rule appended to the verifier's system prompt.
"""
import json
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from neuron_workbench.config import AppConfig
from neuron_workbench.finding_quality import BACKGROUND_RATIONALE, background_kind, background_quotes
from neuron_workbench.models import (
    AuditOutput, AuditResult, AuditStatus, Claim, Evidence, Provenance, ResearchOutput, Source,
)
from neuron_workbench.orchestrator import COMPACT_REPLY_RULE, RESULT_RULE, Orchestrator, system_prompt
from test_orchestrator import FakeAdapter


class KindTests(unittest.TestCase):
    def test_second_hand(self):
        for quote in ("Prior studies have shown that such concept drift leads to significant degradation.",
                      "Studies suggest that AI models may identify SI more sensitively than clinicians.",
                      "Previous work reports 71% accuracy on this benchmark.",
                      "It is well known that larger batches train faster.",
                      "This effect has been reported in several cohorts.",
                      "As shown by Smith et al. the error falls with depth.",
                      "Existing literature finds the method unstable."):
            with self.subTest(quote=quote):
                self.assertEqual(background_kind(quote), "SECOND_HAND")

    def test_argument(self):
        for quote in ("We argue that the fundamental bottleneck lies in execution.",
                      "We demonstrate two research projects that lay the conceptual foundations for it.",
                      "we believe this design generalises"):
            with self.subTest(quote=quote):
                self.assertEqual(background_kind(quote), "ARGUMENT")

    def test_setup_without_outcome(self):
        self.assertEqual(background_kind("The two best-performing methods are combined into a pipeline, which "
                                         "is then evaluated on a dataset of cybersecurity regulations."), "SETUP")
        self.assertEqual(background_kind("Models were tested on 5 datasets."), "SETUP")

    def test_own_results_are_not_background(self):
        for quote in ("The pipeline is evaluated on 3 datasets and improves F1 by 4 points.",
                      "It was tested against GPT-4 and achieved higher recall.",
                      "Ablation studies showing 15-35% performance degradation when components are removed.",
                      "Mobile and edge studies show LoRA plus quantization reduce latency from 500 to 50 ms.",
                      "Our studies have shown a 12% gain.",
                      "Accuracy rose from 61% to 74%.",
                      "We show that the loss falls with depth.",
                      ""):
            with self.subTest(quote=quote):
                self.assertIsNone(background_kind(quote))

    def test_every_quotation_must_be_background(self):
        bg = "We argue that execution is the bottleneck."
        own = "Accuracy rose from 61% to 74%."
        self.assertEqual(background_quotes([bg]), "ARGUMENT")
        self.assertEqual(background_quotes(["Prior work shows X.", bg]), "SECOND_HAND")   # first kind
        self.assertIsNone(background_quotes([bg, own]))
        self.assertIsNone(background_quotes([]))


class ConfigTests(unittest.TestCase):
    def test_switches_off_and_strict(self):
        endpoint = {'provider': 'llamacpp', 'endpoint': 'http://localhost:8080', 'model': 'qwen'}
        config = AppConfig(researcher=endpoint, verifier=endpoint)
        self.assertIs(config.result_gate, False)
        self.assertIs(config.result_rule_prompt, False)
        for name in ('result_gate', 'result_rule_prompt'):
            with self.subTest(name=name), self.assertRaises(ValidationError):
                AppConfig(researcher=endpoint, verifier=endpoint, **{name: 'yes'})


def setup_run(temporary, **switches):
    root = Path(temporary)
    for folder in ('prompts', 'prompts/compact'):
        (root / folder).mkdir()
        for name in ('researcher', 'verifier'):
            (root / folder / (name + '.md')).write_text(('COMPACT ' if 'compact' in folder else '') + name + '\n')
    endpoint = {'provider': 'llamacpp', 'endpoint': 'http://localhost:8080', 'model': 'qwen'}
    return root, AppConfig(researcher=endpoint, verifier=endpoint, **switches)


class PromptTests(unittest.TestCase):
    def test_rule_appended_to_verifier_only(self):
        with tempfile.TemporaryDirectory() as t:
            root, off = setup_run(t)
            on = off.model_copy(update={'result_rule_prompt': True})
            self.assertEqual(system_prompt(root, off, 'verifier'), 'verifier\n')
            self.assertEqual(system_prompt(root, on, 'verifier'), 'verifier\n\n' + RESULT_RULE)
            self.assertEqual(system_prompt(root, on, 'researcher'), 'researcher\n')
            both = on.model_copy(update={'compact_replies': True, 'compact_prompts': True})
            self.assertEqual(system_prompt(root, both, 'verifier'),
                             'COMPACT verifier\n\n' + RESULT_RULE + '\n\n' + COMPACT_REPLY_RULE)
        self.assertIn('FAIL', RESULT_RULE)
        self.assertNotIn('\n\n', RESULT_RULE)


def source(text):
    return Source(source_id='S1', title='S1', content=text, provenance=Provenance(content_hash='untrusted'))


BG = 'Prior studies have shown that concept drift degrades detection performance over time.'
OWN = 'Our detector keeps 91% recall after two years.'
RESEARCH = ResearchOutput(
    evidence=[Evidence(evidence_id='E001', source_id='S1', quotation=BG),
              Evidence(evidence_id='E002', source_id='S1', quotation=OWN)],
    claims=[Claim(claim_id='C001', statement='Concept drift degrades detection performance over time.',
                  source_ids=['S1'], evidence_ids=['E001'], confidence=0.85),
            Claim(claim_id='C002', statement='The detector keeps 91% recall after two years.',
                  source_ids=['S1'], evidence_ids=['E002'], confidence=0.85)])
BOTH_PASS = AuditOutput(results=[AuditResult(claim_id=c, status=AuditStatus.PASS, rationale='Stated.')
                                 for c in ('C001', 'C002')])
ONLY_C002 = AuditOutput(results=[AuditResult(claim_id='C002', status=AuditStatus.PASS, rationale='Stated.')])


class GateTests(unittest.TestCase):
    def run_once(self, temporary, research, verifier_output, **switches):
        root, config = setup_run(temporary, **switches)
        verifier = FakeAdapter(verifier_output)
        run = Orchestrator(root, config, FakeAdapter(research), verifier).run('Q', [source(BG + ' ' + OWN)],
                                                                               queue_findings=True)
        folder = root / 'runs' / run.run_id
        audit = json.loads((folder / 'audit.json').read_text())['results']
        events = [json.loads(line) for line in (folder / 'events.jsonl').read_text().splitlines()]
        return run, verifier, audit, events

    def test_off_changes_nothing(self):
        with tempfile.TemporaryDirectory() as t:
            run, verifier, audit, events = self.run_once(t, RESEARCH, BOTH_PASS)
            self.assertEqual(verifier.calls, 1)
            self.assertEqual([r['status'] for r in audit], ['PASS', 'PASS'])
            self.assertNotIn('CLAIM_FAILED_UNCHECKED', [e['event'] for e in events])

    def test_background_claim_fails_without_the_verifier(self):
        with tempfile.TemporaryDirectory() as t:
            run, verifier, audit, events = self.run_once(t, RESEARCH, ONLY_C002, result_gate=True)
            self.assertEqual(verifier.calls, 1)
            self.assertEqual([r['claim_id'] for r in audit], ['C001', 'C002'])
            self.assertEqual(audit[0]['status'], 'FAIL')
            self.assertEqual(audit[0]['rationale'], BACKGROUND_RATIONALE.format(kind='SECOND_HAND'))
            self.assertEqual(audit[1]['status'], 'PASS')
            unchecked = [e for e in events if e['event'] == 'CLAIM_FAILED_UNCHECKED']
            self.assertEqual([(e['claim_id'], e['reason']) for e in unchecked],
                             [('C001', 'background, not a result')])
            self.assertEqual(run.status, 'COMPLETED')

    def test_only_background_skips_the_call(self):
        only = RESEARCH.model_copy(update={'claims': RESEARCH.claims[:1]})
        with tempfile.TemporaryDirectory() as t:
            run, verifier, audit, events = self.run_once(t, only, None, result_gate=True)
            self.assertEqual(verifier.calls, 0)
            self.assertEqual([r['status'] for r in audit], ['FAIL'])
            self.assertIn('VERIFIER_SKIPPED', [e['event'] for e in events])
            self.assertEqual(run.status, 'COMPLETED')


if __name__ == '__main__':
    unittest.main()
