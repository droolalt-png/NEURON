import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from neuron_workbench.cli import main
from neuron_workbench.config import AppConfig
from neuron_workbench.context import ContextBudgetExceeded, research_context
from neuron_workbench.models import AuditOutput, AuditResult, AuditStatus, Claim, Evidence, Provenance, ResearchOutput, ResearchTask, Source
from neuron_workbench.orchestrator import Orchestrator
from neuron_workbench.retrieval import EvidencePacket, RetrievalLimits, compile_evidence


def source(identity, text):
    return Source(source_id=identity, title=identity, content=text,
                  provenance=Provenance(content_hash='false-supplied-hash', url='https://' + identity + '.example'))


class Adapter:
    def __init__(self, output):
        self.output, self.calls = output, []
    def generate(self, system, user, model):
        self.calls.append(user)
        return self.output


class RetrievalTests(unittest.TestCase):
    def test_unicode_roundtrip_offsets_provenance_and_omissions(self):
        originals = [source('S1', '🌡️ 前文\n' + 'unrelated note. ' * 50 + '\n\nThermal value is 42 °C.\n'),
                     source('S2', 'Unrelated observations only.')]
        packet = compile_evidence('thermal value', originals, RetrievalLimits(max_passage_characters=256))
        self.assertTrue(packet.passages)
        restored = EvidencePacket.model_validate_json(packet.serialized())
        restored.validate_sources(originals)
        self.assertEqual(packet.serialized(), compile_evidence('thermal value', originals, RetrievalLimits(max_passage_characters=256)).serialized())
        for descriptor, original in zip(packet.sources, originals):
            self.assertNotEqual(descriptor.content_hash, 'false-supplied-hash')
            self.assertEqual(descriptor.provenance.url, original.provenance.url)
            ranges = [(r.start, r.end) for r in descriptor.omitted_ranges]
            ranges += [(p.start, p.end) for p in packet.passages if p.source_id == descriptor.source_id]
            self.assertEqual(''.join(original.content[a:b] for a, b in sorted(ranges)), original.content)
        self.assertEqual(packet.sources[1].omitted_characters, len(originals[1].content))

    def test_duplicate_text_keeps_distinct_source_provenance(self):
        originals = [source('S1', 'Thermal value is 42.'), source('S2', 'Thermal value is 42.')]
        packet = compile_evidence('thermal', originals)
        self.assertEqual({p.source_id for p in packet.passages}, {'S1', 'S2'})
        self.assertNotEqual(packet.sources[0].provenance.url, packet.sources[1].provenance.url)

    def test_budget_count_and_long_unbroken_text_are_bounded(self):
        originals = [source('S1', ('thermal ' + 'z' * 1000 + '\n') * 20)]
        limits = RetrievalLimits(max_packet_characters=3000, max_passages=2,
                                 max_passage_characters=256, max_candidates=3)
        packet = compile_evidence('thermal', originals, limits)
        self.assertLessEqual(len(packet.serialized()), 3000)
        self.assertLessEqual(len(packet.passages), 2)
        self.assertTrue(all(len(p.text) <= 256 for p in packet.passages))
        packet.validate_sources(originals)
        with self.assertRaisesRegex(ValueError, 'source character'):
            compile_evidence('thermal', originals, RetrievalLimits(max_source_characters=100))
        huge_metadata = source('S1', 'thermal')
        huge_metadata.title = 'x' * 5000
        with self.assertRaisesRegex(ValueError, 'metadata'):
            compile_evidence('thermal', [huge_metadata], RetrievalLimits(max_packet_characters=1000))

    def test_no_match_records_complete_omissions(self):
        packet = compile_evidence('thermal', [source('S1', 'No relevant terms.')])
        self.assertEqual(packet.passages, [])
        self.assertEqual(packet.sources[0].omitted_characters, len('No relevant terms.'))
        self.assertIn('not evidence of absence', packet.limitation)

    def test_short_metric_labels_and_numbers_are_searchable(self):
        for query in ('pH', 'IS', '42'):
            with self.subTest(query=query):
                packet = compile_evidence(query, [source('S1', 'pH is 7; IS is 8.54; score is 42.')])
                self.assertTrue(packet.passages)
        self.assertEqual(compile_evidence('IS', [source('S1', 'This is an unrelated statement.')]).passages, [])

    def test_default_run_still_supplies_full_sources_without_packet(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, config = setup(temporary)
            research = ResearchOutput(evidence=[Evidence(evidence_id='E1', source_id='S1', quotation='Unrelated but preserved')],
                                      claims=[Claim(claim_id='C1', statement='It is unrelated.', source_ids=['S1'],
                                                    evidence_ids=['E1'], confidence=0.5)])
            researcher = Adapter(research)
            verifier = Adapter(AuditOutput(results=[AuditResult(claim_id='C1', status=AuditStatus.UNCERTAIN, rationale='r')]))
            run = Orchestrator(root, config, researcher, verifier).run('thermal', [source('S1', 'Unrelated but preserved.')])
            self.assertIn('Unrelated but preserved.', researcher.calls[0])
            self.assertIn('Unrelated but preserved.', verifier.calls[0])
            self.assertFalse((root / 'runs' / run.run_id / 'evidence_packet.json').exists())

    def test_tampering_with_text_offsets_hash_or_omissions_fails(self):
        originals = [source('S1', 'Thermal value is 42.')]
        original = compile_evidence('thermal', originals)
        for target in ('text', 'start', 'hash', 'omission'):
            data = original.model_dump(mode='json')
            if target == 'text': data['passages'][0]['text'] = 'Fabricated'
            if target == 'start': data['passages'][0]['start'] = 1
            if target == 'hash': data['sources'][0]['content_hash'] = 'bad'
            if target == 'omission': data['sources'][0]['omitted_characters'] = 99
            with self.subTest(target=target), self.assertRaises(ValueError):
                EvidencePacket.model_validate(data).validate_sources(originals)

    def test_focused_pipeline_keeps_distant_counterevidence_for_verifier(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, config = setup(temporary)
            original = source('S1', 'Thermal claim is 42 units.\n\n' + 'Unrelated filler. ' * 150 + '\n\nCorrection: the earlier claim is withdrawn.')
            config.retrieval = RetrievalLimits(max_passage_characters=256, max_passages=1)
            research = ResearchOutput(evidence=[Evidence(evidence_id='E1', source_id='S1', quotation='Thermal claim is 42 units.')],
                claims=[Claim(claim_id='C1', statement='Thermal claim is 42 units.', source_ids=['S1'], evidence_ids=['E1'], confidence=.8)])
            researcher, verifier = Adapter(research), Adapter(AuditOutput(results=[AuditResult(claim_id='C1', status='FAIL', rationale='Withdrawn later in source.')]))
            run = Orchestrator(root, config, researcher, verifier).run('thermal', [original], focused_evidence=True)
            self.assertEqual(run.status, 'COMPLETED')
            self.assertNotIn('Correction:', researcher.calls[0])
            self.assertIn('Correction:', verifier.calls[0])
            self.assertIn('omitted_ranges', researcher.calls[0])
            path = root / 'runs' / run.run_id
            packet_bytes = (path / 'evidence_packet.json').read_bytes()
            packet = EvidencePacket.model_validate_json(packet_bytes)
            packet.validate_sources([original])
            self.assertEqual(json.loads((path / 'sources.json').read_text())[0]['content'], original.content)
            self.assertFalse((root / 'data/neuron.db').exists())
            compile_evidence('new task', [original])
            self.assertEqual((path / 'evidence_packet.json').read_bytes(), packet_bytes)

    def test_out_of_packet_quotation_stops_before_verification(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, config = setup(temporary)
            research = ResearchOutput(evidence=[Evidence(evidence_id='E1', source_id='S1', quotation='Fabricated quotation')], claims=[])
            verifier = Adapter(None)
            with self.assertRaisesRegex(ValueError, 'verbatim'):
                Orchestrator(root, config, Adapter(research), verifier).run('thermal', [source('S1', 'Thermal is 42.')], focused_evidence=True, promote_memory=True)
            self.assertEqual(verifier.calls, [])
            self.assertFalse((root / 'data/neuron.db').exists())

    def test_no_match_and_verifier_overflow_spend_no_calls(self):
        for question, text, expected in [('missingword', 'Thermal data', ValueError),
                                         ('thermal', 'Thermal. ' * 7000, ContextBudgetExceeded)]:
            with self.subTest(question=question), tempfile.TemporaryDirectory() as temporary:
                root, config = setup(temporary)
                researcher, verifier = Adapter(None), Adapter(None)
                with self.assertRaises(expected):
                    Orchestrator(root, config, researcher, verifier).run(question, [source('S1', text)], focused_evidence=True)
                self.assertEqual(researcher.calls + verifier.calls, [])
                path = next((root / 'runs').iterdir())
                self.assertTrue((path / 'evidence_packet.json').exists())
                self.assertEqual(json.loads((path / 'run.json').read_text())['status'], 'FAILED')

    def test_preview_is_model_free_and_does_not_write_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, _ = setup(temporary)
            config_file = root / 'config.toml'
            config_file.write_text('[researcher]\nprovider="llamacpp"\nendpoint="http://localhost:8080"\nmodel="qwen"\n[verifier]\nprovider="llamacpp"\nendpoint="http://localhost:8080"\nmodel="qwen"\n')
            output = io.StringIO()
            with patch('neuron_workbench.cli.Path.cwd', return_value=root), patch('sys.stdout', output), patch('neuron_workbench.cli._adapter') as adapter:
                result = main(['thermal', '--text', 'Thermal is 42.', '--preview-evidence', '--config', str(config_file)])
            self.assertEqual(result, 0)
            self.assertTrue(json.loads(output.getvalue())['passages'])
            adapter.assert_not_called()
            self.assertFalse((root / 'runs').exists())


def setup(temporary):
    root = Path(temporary)
    (root / 'prompts').mkdir()
    for role in ('researcher', 'verifier'):
        (root / 'prompts' / (role + '.md')).write_text(role)
    endpoint = {'provider': 'llamacpp', 'endpoint': 'http://localhost:8080', 'model': 'qwen'}
    return root, AppConfig(researcher=endpoint, verifier=endpoint)
