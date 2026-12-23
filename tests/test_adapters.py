import unittest

from neuron_workbench.adapters import AdapterError, HealthStatus, LlamaCppAdapter, OllamaAdapter
from neuron_workbench.adapters.base import ModelAdapter
from neuron_workbench.models import AuditOutput, ResearchOutput


class FakeTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, method, url, payload, timeout):
        self.requests.append((method, url, payload, timeout))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class AdapterTests(unittest.TestCase):
    def test_raw_json_is_accepted(self):
        result = ModelAdapter._parse_content('{"evidence":[],"claims":[]}', ResearchOutput)
        self.assertEqual(result.claims, [])

    def test_json_fenced_json_is_accepted(self):
        content = '```json\n{"evidence":[],"claims":[]}\n```'
        result = ModelAdapter._parse_content(content, ResearchOutput)
        self.assertEqual(result.claims, [])

    def test_unlabelled_fenced_json_is_accepted(self):
        content = '```\n{"evidence":[],"claims":[]}\n```'
        result = ModelAdapter._parse_content(content, ResearchOutput)
        self.assertEqual(result.claims, [])

    def test_prose_surrounding_json_is_rejected(self):
        content = 'Here is the result:\n```json\n{"evidence":[],"claims":[]}\n```'
        with self.assertRaises(AdapterError):
            ModelAdapter._parse_content(content, ResearchOutput)

    def test_leading_think_block_is_dropped(self):   # qwen3 on Ollama or llama.cpp
        for content in ('<think>\nThe source says {x}.\n</think>\n\n{"evidence":[],"claims":[]}',
                        '<think>\n\n</think>\n```json\n{"evidence":[],"claims":[]}\n```'):
            self.assertEqual(ModelAdapter._parse_content(content, ResearchOutput).claims, [])

    def test_think_block_does_not_excuse_prose(self):
        for content in ('<think>ok</think>\nHere it is: {"evidence":[],"claims":[]}',
                        '{"evidence":[],"claims":[]}\n<think>ok</think>',
                        '<think>ok</think><think>again</think>{"evidence":[],"claims":[]}'):
            with self.assertRaises(AdapterError):
                ModelAdapter._parse_content(content, ResearchOutput)

    def test_malformed_fenced_json_is_rejected(self):
        with self.assertRaises(AdapterError):
            ModelAdapter._parse_content('```json\n{"evidence": [}\n```', ResearchOutput)

    def test_arbitrary_fence_label_is_rejected(self):
        content = '```text\n{"evidence":[],"claims":[]}\n```'
        with self.assertRaises(AdapterError):
            ModelAdapter._parse_content(content, ResearchOutput)

    def test_actual_live_misshaped_research_response_is_rejected(self):
        content = '''```json
{
  "claims": [
    {"claim_id": "C001", "text": "Two plus two equals four.", "evidence_ids": ["E001"]}
  ]
}
```'''
        with self.assertRaises(AdapterError):
            ModelAdapter._parse_content(content, ResearchOutput)

    def test_direct_adapter_rejects_external_endpoint(self):
        with self.assertRaises(ValueError):
            OllamaAdapter("https://example.com", "qwen", 3, FakeTransport([]))

    def test_llamacpp_health_and_generation(self):
        transport = FakeTransport([
            (200, {"status": "ok"}),
            (200, {"choices": [{"message": {"content": '{"evidence":[],"claims":[]}'}, "finish_reason": "stop"}]}),
        ])
        adapter = LlamaCppAdapter("http://localhost:8080", "qwen", 3, transport)
        result = adapter.generate("system", "user", ResearchOutput)
        self.assertEqual(result.claims, [])
        self.assertEqual(transport.requests[1][1], "http://localhost:8080/v1/chat/completions")
        response_format = transport.requests[1][2]["response_format"]
        self.assertEqual(response_format["type"], "json_schema")
        self.assertTrue(response_format["json_schema"]["strict"])
        self.assertEqual(response_format["json_schema"]["schema"]["required"], ["evidence", "claims"])
        self.assertNotIn("schema", response_format)

    def test_ollama_missing_model(self):
        transport = FakeTransport([(200, {"models": [{"name": "other"}]})])
        adapter = OllamaAdapter("http://localhost:11434", "qwen2.5:7b", 3, transport)
        self.assertEqual(adapter.health().status, HealthStatus.MISSING)

    def test_ollama_generation(self):
        transport = FakeTransport([
            (200, {"models": [{"name": "qwen2.5:7b"}]}),
            (200, {"message": {"content": '{"results":[]}'}, "done": True, "done_reason": "stop"}),
        ])
        adapter = OllamaAdapter("http://localhost:11434", "qwen2.5:7b", 3, transport)
        result = adapter.generate("system", "user", AuditOutput)
        self.assertEqual(result.results, [])
        request = transport.requests[1][2]
        self.assertEqual(request["format"]["required"], ["results"])
        self.assertNotIn("response_format", request)


    def test_incomplete_responses_are_processing_failures_not_parse_errors(self):
        # Shape of the 2026-10-04 desktop failure: a short JSON prefix, no completion flag and
        # no token counts. It must fail as an incomplete response, never be parsed or accepted.
        ollama_health = (200, {"models": [{"name": "llama3.2:3b"}]})
        cases = (
            ("ollama not done", OllamaAdapter, "http://localhost:11434", ollama_health,
             {"message": {"content": '{\n '}, "done": False}, "stop reason not reported, 3 output"),
            ("ollama no done flag", OllamaAdapter, "http://localhost:11434", ollama_health,
             {"message": {"content": '{\n  "results":'}}, "stop reason not reported, 14 output"),
            ("ollama unload", OllamaAdapter, "http://localhost:11434", ollama_health,
             {"message": {"content": '{\n  "'}, "done": True, "done_reason": "unload"}, "stop reason unload"),
            ("openai no finish reason", LlamaCppAdapter, "http://localhost:8080", (200, {"status": "ok"}),
             {"choices": [{"message": {"content": '{\n '}}]}, "stop reason not reported, 3 output"),
            ("openai filtered", LlamaCppAdapter, "http://localhost:8080", (200, {"status": "ok"}),
             {"choices": [{"message": {"content": '{"results":[]}'}, "finish_reason": "content_filter"}]},
             "stop reason content_filter"),
        )
        for name, cls, endpoint, health, body, message in cases:
            with self.subTest(name):
                adapter = cls(endpoint, "llama3.2:3b", 3, FakeTransport([health, (200, body)]))
                with self.assertRaisesRegex(AdapterError, "incomplete response") as caught:
                    adapter.generate("system", "user", AuditOutput)
                self.assertIn(message, str(caught.exception))
                self.assertNotIn("invalid structured output", str(caught.exception))
                self.assertIsNone(adapter.last_usage.output_tokens)

    def test_complete_ollama_reply_without_done_reason_is_still_accepted(self):
        # Older Ollama builds send "done": true without done_reason.
        transport = FakeTransport([(200, {"models": [{"name": "qwen"}]}),
                                   (200, {"message": {"content": '{"results":[]}'}, "done": True})])
        adapter = OllamaAdapter("http://localhost:11434", "qwen", 3, transport)
        self.assertEqual(adapter.generate("system", "user", AuditOutput).results, [])
        self.assertIsNone(adapter.last_usage.stop_reason)

if __name__ == "__main__":
    unittest.main()
