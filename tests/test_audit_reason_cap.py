"""The checker cannot spend its whole reply repeating escalation reasons.

RUN-20261104T214647Z-f2a3a1ba: llama3.1:8b repeated "BUDGET_EXHAUSTED" until its 1,024 output tokens
were gone, so a paper whose claims it had already judged was lost."""
import unittest

from neuron_workbench.adapters.ollama import OllamaAdapter
from neuron_workbench.models import AuditOutput, EscalationReason
from test_adapters import FakeTransport


class AuditReasonCapTests(unittest.TestCase):
    def test_schema_sent_to_the_model_allows_each_reason_at_most_once(self):
        reply = {"choices": [{"message": {"content": '{"results": []}'}, "finish_reason": "stop"}]}
        transport = FakeTransport([(200, {"models": [{"name": "m"}]}), (200, reply)])
        OllamaAdapter("http://localhost:11434", "m", 3, transport, api="openai").generate("s", "u", AuditOutput)
        payload = transport.requests[-1][2]
        schema = payload["response_format"]["json_schema"]["schema"]
        reasons = schema["$defs"]["AuditResult"]["properties"]["escalation_reasons"]
        self.assertEqual(reasons["maxItems"], len(EscalationReason))

    def test_a_backend_that_ignores_the_cap_is_still_read(self):
        audit = AuditOutput.model_validate({"results": [{
            "claim_id": "C001", "status": "FAIL", "rationale": "r",
            "escalation_reasons": ["BUDGET_EXHAUSTED"] * 9}]})
        self.assertEqual(len(audit.results[0].escalation_reasons), 9)


if __name__ == "__main__":
    unittest.main()
