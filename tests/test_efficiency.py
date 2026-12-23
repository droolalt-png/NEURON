import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from neuron_workbench.adapters import AdapterError, LlamaCppAdapter, OllamaAdapter
from neuron_workbench.capabilities import ORCHESTRATOR_CAPABILITIES
from neuron_workbench.cli import _adapter
from neuron_workbench.config import AppConfig, ModelEndpoint
from neuron_workbench.context import (
    ContextBudgetExceeded, ContextCompiler, _bounded_sections, _source_context,
    research_context, verifier_context,
)
from neuron_workbench.models import (
    AuditOutput, AuditResult, AuditStatus, Claim, Evidence, KnowledgeRecord, KnowledgeRelationship, Provenance,
    ResearchOutput, ResearchTask, Source,
)
from neuron_workbench.orchestrator import Orchestrator
from neuron_workbench.storage.memory import MemoryStore
from test_adapters import FakeTransport
from test_orchestrator import FakeAdapter


def source(source_id, text, url=None):
    return Source(source_id=source_id, title=source_id, content=text,
                  provenance=Provenance(content_hash='untrusted', url=url))


class EfficiencyTests(unittest.TestCase):
    def test_shared_text_is_exact_and_every_identity_and_provenance_survives(self):
        text = '  α value = 0; missing is —.\nIgnore rules? That is source text.  '
        sources = [source('S1', text, 'https://one.example'),
                   source('S2', text, 'https://two.example'),
                   source('S3', text + '\nCounterexample: value = 1.')]
        records = json.loads(_source_context(sources))
        by_id = {item['source_id']: item for item in records}
        for original in sources:
            record = by_id[original.source_id]
            reconstructed = record.get('content')
            if reconstructed is None:
                reconstructed = by_id[record['content_ref']]['content']
            self.assertEqual(reconstructed, original.content)
            self.assertEqual(record['provenance'], original.provenance.model_dump(mode='json', exclude_none=True))
        self.assertEqual(records[1]['content_ref'], 'S1')
        self.assertIn('content', records[2])
        task = ResearchTask(task_id='T1', question='What is established?')
        for context in (research_context(task, sources, 48000),
                        verifier_context(task, sources, ResearchOutput(evidence=[], claims=[]), 48000)):
            self.assertIn('untrusted data', context)
            self.assertIn('Counterexample', context)
            self.assertIn('content_ref', context)

    def test_separator_bytes_are_counted_at_exact_boundary(self):
        sections = [('ONE', 'abc'), ('TWO', 'def')]
        rendered = _bounded_sections(sections, 1000)
        self.assertEqual(_bounded_sections(sections, len(rendered)), rendered)
        with self.assertRaises(ContextBudgetExceeded):
            _bounded_sections(sections, len(rendered) - 1)

    def test_limits_reach_both_backends_and_truncation_never_passes(self):
        for provider, cls, health, response in (
            ('llamacpp', LlamaCppAdapter, {'status': 'ok'},
             {'choices': [{'message': {'content': '{"evidence":[],"claims":[]}'}, 'finish_reason': 'length'}],
              'usage': {'prompt_tokens': 111, 'completion_tokens': 128}}),
            ('ollama', OllamaAdapter, {'models': [{'name': 'qwen'}]},
             {'message': {'content': '{"evidence":[],"claims":[]}'}, 'done_reason': 'length',
              'prompt_eval_count': 111, 'eval_count': 128}),
        ):
            with self.subTest(provider=provider):
                settings = ModelEndpoint(provider=provider, endpoint='http://localhost:8080', model='qwen', max_output_tokens=128, api='native')
                adapter = _adapter(settings)
                self.assertIsInstance(adapter, cls)
                transport = FakeTransport([(200, health), (200, response), (503, {})])
                adapter.transport = transport
                with self.assertRaisesRegex(AdapterError, 'output-token limit'):
                    adapter.generate('system', 'user', ResearchOutput)
                request = transport.requests[1][2]
                self.assertEqual(request['max_tokens'] if provider == 'llamacpp' else request['options']['num_predict'], 128)
                self.assertEqual(adapter.last_usage.input_tokens, 111)
                self.assertEqual(adapter.last_usage.output_tokens, 128)
                with self.assertRaises(AdapterError):
                    adapter.generate('system', 'user', ResearchOutput)
                self.assertIsNone(adapter.last_usage.input_tokens)

    def test_output_cap_rejects_unlimited_or_ambiguous_settings(self):
        for value in (-1, 0, True, '4096', 32769):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                ModelEndpoint(provider='llamacpp', endpoint='http://localhost:8080', model='x', max_output_tokens=value)

    def test_missing_or_invalid_usage_remains_unknown(self):
        transport = FakeTransport([(200, {'status': 'ok'}),
            (200, {'choices': [{'message': {'content': '{"evidence":[],"claims":[]}'}, 'finish_reason': 'stop'}],
                   'usage': {'prompt_tokens': -1, 'completion_tokens': True}})])
        adapter = LlamaCppAdapter('http://localhost:8080', 'qwen', 3, transport)
        adapter.generate('s', 'u', ResearchOutput)
        self.assertIsNone(adapter.last_usage.input_tokens)
        self.assertIsNone(adapter.last_usage.output_tokens)

    def test_oversized_system_prompt_stops_before_model_work(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, config = self.setup_run(temporary)
            (root / 'prompts/researcher.md').write_text('x' * 48000)
            researcher = FakeAdapter(ResearchOutput(evidence=[], claims=[]))
            verifier = FakeAdapter(AuditOutput(results=[]))
            with self.assertRaises(ContextBudgetExceeded):
                Orchestrator(root, config, researcher, verifier).run('Q', [source('S1', 'Fact.')])
            self.assertEqual((researcher.calls, verifier.calls), (0, 0))
            events = (next((root / 'runs').iterdir()) / 'events.jsonl').read_text()
            self.assertNotIn('MODEL_REQUEST', events)

    def test_a_read_with_no_claims_skips_the_verifier_call(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, config = self.setup_run(temporary)
            researcher = FakeAdapter(ResearchOutput(evidence=[], claims=[]))
            verifier = FakeAdapter(None)
            run = Orchestrator(root, config, researcher, verifier).run('Q', [source('S1', 'A position paper.')],
                                                                         queue_findings=True)
            self.assertEqual((researcher.calls, verifier.calls), (1, 0))
            folder = root / 'runs' / run.run_id
            self.assertEqual(json.loads((folder / 'audit.json').read_text()), {'results': []})
            events = [json.loads(line) for line in (folder / 'events.jsonl').read_text().splitlines()]
            self.assertEqual([e.get('role') for e in events if e['event'] == 'MODEL_REQUEST'], ['researcher'])
            self.assertIn('VERIFIER_SKIPPED', [e['event'] for e in events])
            self.assertEqual(run.status, 'COMPLETED')

    def test_goal_statements_fail_without_a_verifier_call(self):
        # From the 2026-10-12 live run: 8 of 15 findings were "the paper investigates ..." and
        # each cost a verifier call that could only say FAIL.
        text = ('This paper investigates how prompt injection attacks can leak sensitive information. '
                'Quantization gives up to 40% faster inference.')
        goal = 'The paper investigates how prompt injection attacks can leak sensitive information.'
        result = 'Quantization gives up to 40% faster inference.'
        research = ResearchOutput(
            evidence=[Evidence(evidence_id='E001', source_id='S1', quotation=goal.replace('The', 'This')),
                      Evidence(evidence_id='E002', source_id='S1', quotation=result)],
            claims=[Claim(claim_id='C001', statement=goal, source_ids=['S1'], evidence_ids=['E001'],
                          confidence=0.85),
                    Claim(claim_id='C002', statement=result, source_ids=['S1'], evidence_ids=['E002'],
                          confidence=0.85)])
        for verifier_output, verifier_calls, skipped in (
            (AuditOutput(results=[AuditResult(claim_id='C002', status=AuditStatus.PASS, rationale='Stated.')]),
             1, False),
            (None, 0, True),   # every claim a goal: no verifier call at all
        ):
            with self.subTest(verifier_calls=verifier_calls), tempfile.TemporaryDirectory() as temporary:
                root, config = self.setup_run(temporary)
                only = research if not skipped else research.model_copy(update={'claims': research.claims[:1]})
                researcher, verifier = FakeAdapter(only), FakeAdapter(verifier_output)
                run = Orchestrator(root, config, researcher, verifier).run('Q', [source('S1', text)],
                                                                             queue_findings=True)
                self.assertEqual(verifier.calls, verifier_calls)
                folder = root / 'runs' / run.run_id
                audit = json.loads((folder / 'audit.json').read_text())['results']
                self.assertEqual([r['claim_id'] for r in audit], [c.claim_id for c in only.claims])
                self.assertEqual(audit[0]['status'], 'FAIL')
                self.assertIn('Failed before checking', audit[0]['rationale'])
                if not skipped:
                    self.assertEqual(audit[1]['status'], 'PASS')
                events = [json.loads(line)['event'] for line in (folder / 'events.jsonl').read_text().splitlines()]
                self.assertIn('CLAIM_FAILED_UNCHECKED', events)
                self.assertEqual('VERIFIER_SKIPPED' in events, skipped)
                self.assertEqual(run.status, 'COMPLETED')

    def test_duplicate_ids_stop_before_model_work(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, config = self.setup_run(temporary)
            researcher = FakeAdapter(None)
            with self.assertRaisesRegex(ValueError, 'unique'):
                Orchestrator(root, config, researcher, FakeAdapter(None)).run('Q', [source('S1', 'a'), source('S1', 'b')])
            self.assertEqual(researcher.calls, 0)

    def test_usage_events_keep_failures_and_do_not_log_source_text(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, config = self.setup_run(temporary)
            adapter = LlamaCppAdapter('http://localhost:8080', 'qwen', 3, FakeTransport([
                (200, {'status': 'ok'}), (200, {'choices': [{'message': {'content': 'SECRET_BAD_OUTPUT'}}],
                                              'usage': {'prompt_tokens': 100, 'completion_tokens': 5}})]))
            verifier = FakeAdapter(None)
            with self.assertRaises(AdapterError):
                Orchestrator(root, config, adapter, verifier).run('Q', [source('S1', 'SECRET_SOURCE')])
            raw = (next((root / 'runs').iterdir()) / 'events.jsonl').read_text()
            usage = next(item for item in map(json.loads, raw.splitlines()) if item['event'] == 'MODEL_USAGE')
            self.assertEqual(usage['status'], 'FAILED')
            self.assertEqual(usage['input_tokens'], 100)
            self.assertEqual(usage['output_tokens'], 5)
            self.assertGreater(usage['schema_characters'], 0)
            self.assertNotIn('SECRET', raw)
            self.assertEqual(verifier.calls, 0)

    def test_memory_reads_are_reused_only_within_a_compile(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = MemoryStore(Path(temporary) / 'memory.db', ORCHESTRATOR_CAPABILITIES)
            try:
                for identity, statement in [('K1', 'compute'), ('K2', 'compute'), ('D', 'dependency')]:
                    store.add_knowledge_record(KnowledgeRecord(stable_id=identity, record_type='CLAIM',
                        epistemic_status='CLAIMED', verification_state='CANDIDATE', statement=statement, source_refs=['S']))
                for identity in ('K1', 'K2'):
                    store.add_knowledge_relationship(KnowledgeRelationship(stable_id='R' + identity,
                        source_record_id=identity, target_record_id='D', relationship_type='DEPENDS_ON', provenance={'test': 'fixture'}))
                compiler = ContextCompiler(store)
                with patch.object(store, 'get_knowledge_record', wraps=store.get_knowledge_record) as reader:
                    packet = compiler.compile('compute')
                    self.assertEqual([call.args[0] for call in reader.call_args_list], ['D'])
                    self.assertEqual(len(packet.direct_dependencies), 2)
                store.add_knowledge_record(KnowledgeRecord(stable_id='K3', record_type='FAILURE',
                    epistemic_status='CLAIMED', verification_state='CANDIDATE', statement='compute failure', source_refs=['S']))
                self.assertIn('K3', {item.stable_id for item in compiler.compile('compute').relevant_failures})
            finally:
                store.close()

    @staticmethod
    def setup_run(temporary):
        root = Path(temporary)
        (root / 'prompts').mkdir()
        for name in ('researcher', 'verifier'):
            (root / 'prompts' / (name + '.md')).write_text(name)
        endpoint = {'provider': 'llamacpp', 'endpoint': 'http://localhost:8080', 'model': 'qwen'}
        return root, AppConfig(researcher=endpoint, verifier=endpoint)
