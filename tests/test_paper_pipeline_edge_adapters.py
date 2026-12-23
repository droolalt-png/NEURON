"""Bug hunt: malformed model-server replies must become a health status or AdapterError,
never a raw JSONDecodeError/TypeError that escapes the loop's health check."""
import unittest
from unittest import mock

from neuron_workbench.adapters.base import AdapterError, HealthStatus, urllib_transport
from neuron_workbench.adapters.llamacpp import LlamaCppAdapter
from neuron_workbench.adapters.ollama import OllamaAdapter
from neuron_workbench.models import AuditOutput


class FakeHttpResponse:
    def __init__(self, body: bytes, status: int = 200):
        self.body, self.status = body, status

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def serving(body: bytes):
    return mock.patch("neuron_workbench.adapters.base.urlopen", return_value=FakeHttpResponse(body))


class NonJsonReplyTests(unittest.TestCase):
    def test_transport_turns_a_non_json_200_body_into_an_adapter_error(self):
        # Another program on the model port (a web UI, a proxy page) answers with HTML.
        with serving(b"<html><body>It works</body></html>"):
            with self.assertRaises(AdapterError):
                urllib_transport("GET", "http://127.0.0.1:11434/api/tags", None, 1.0)

    def test_health_reports_an_error_instead_of_raising(self):
        for adapter in (OllamaAdapter("http://127.0.0.1:11434", "m", 1.0),
                        LlamaCppAdapter("http://127.0.0.1:8080", "m", 1.0)):
            with serving(b"<html>not a model server</html>"):
                result = adapter.health()
            self.assertIsNot(result.status, HealthStatus.READY)

    def test_generate_raises_adapter_error_on_non_json_reply(self):
        adapter = LlamaCppAdapter("http://127.0.0.1:8080", "m", 1.0)
        with serving(b"\xff\xfe garbage"):
            with self.assertRaises(AdapterError):
                adapter.generate("s", "u", AuditOutput)


class OllamaTagsShapeTests(unittest.TestCase):
    def test_null_or_malformed_model_list_is_missing_not_a_crash(self):
        for body in ({"models": None}, {"models": ["m", 3]}, {"models": "m"}, []):
            adapter = OllamaAdapter("http://127.0.0.1:11434", "m", 1.0,
                                    transport=lambda *args, body=body: (200, body))
            self.assertIs(adapter.health().status, HealthStatus.MISSING, body)
        llama = LlamaCppAdapter("http://127.0.0.1:8080", "m", 1.0, transport=lambda *args: (200, []))
        self.assertIs(llama.health().status, HealthStatus.ERROR)


if __name__ == "__main__":
    unittest.main()
