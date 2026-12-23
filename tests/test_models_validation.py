"""Bug hunt (config area): models.toml settings that load but are ignored or misapplied."""
import hashlib
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from neuron_workbench.cli import _adapter
from neuron_workbench.config import AppConfig
from neuron_workbench.identity import FAIL, PASS, verify_identity
from neuron_workbench.models import (AuditOutput, AuditResult, AuditStatus, Claim, Evidence, Provenance,
                                     ResearchOutput, Source)
from neuron_workbench.orchestrator import Orchestrator
from test_orchestrator import FakeAdapter

OLLAMA = {"provider": "ollama", "endpoint": "http://127.0.0.1:11434", "model": "qwen2.5:7b"}


class IdentityFamily(unittest.TestCase):
    """identity.py: "The researcher and verifier must resolve to different weights and different
    model families." With no family pinned the lineage is unknown, yet strict mode said PASS."""

    def test_strict_diversity_does_not_pass_without_families(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            files = {}
            for name in ("qwen", "qwen-finetune"):
                files[name] = folder / f"{name}.gguf"
                files[name].write_bytes(f"GGUF-{name}".encode())
            binary = folder / "llama-server"
            binary.write_bytes(b"ELF")

            def role(port, name):
                path = files[name]
                return {"provider": "llamacpp", "endpoint": f"http://127.0.0.1:{port}", "model": name,
                        "model_path": str(path), "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "server_binary": str(binary),
                        "server_binary_sha256": hashlib.sha256(b"ELF").hexdigest()}

            config = AppConfig.model_validate({"researcher": role(8080, "qwen"),
                                               "verifier": role(8081, "qwen-finetune")})
            props = {"http://127.0.0.1:8080": str(files["qwen"]), "http://127.0.0.1:8081": str(files["qwen-finetune"])}
            report = verify_identity(config, strict=True,
                                     props_fetcher=lambda url, _t: {"model_path": props[url], "build_info": "b1"})
            diversity = [status for name, status, _d in report.checks if name == "identity diversity"]
            self.assertNotEqual(diversity, [PASS], "same-family self-approval would pass the strict launch gate")
            self.assertEqual(diversity, [FAIL])


class BinaryPinWithoutBinary(unittest.TestCase):
    def test_binary_pin_without_binary_path_is_rejected(self):
        # Like model_sha256 without model_path: the pin is never checked, silently.
        role = {"provider": "llamacpp", "endpoint": "http://127.0.0.1:8080", "model": "m",
                "server_binary_sha256": "0" * 64}
        with self.assertRaises(ValidationError):
            AppConfig.model_validate({"researcher": role, "verifier": {**role, "endpoint": "http://127.0.0.1:8081"}})


class ResearchRounds(unittest.TestCase):
    def test_more_rounds_do_not_silently_drop_budget_exhausted(self):
        """No second research round exists; max_research_rounds > 1 only removed the escalation."""
        try:
            config = AppConfig.model_validate({
                "researcher": {"provider": "llamacpp", "endpoint": "http://localhost:8080", "model": "x"},
                "verifier": OLLAMA, "limits": {"max_research_rounds": 3}})
        except ValidationError:
            return
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "prompts").mkdir()
            (root / "prompts" / "researcher.md").write_text("research", encoding="utf-8")
            (root / "prompts" / "verifier.md").write_text("verify", encoding="utf-8")
            source = Source(source_id="S001", title="S", content="Ambiguous.", provenance=Provenance(content_hash="x"))
            research = ResearchOutput(
                evidence=[Evidence(evidence_id="E001", source_id="S001", quotation="Ambiguous.")],
                claims=[Claim(claim_id="C001", statement="Maybe", source_ids=["S001"],
                              evidence_ids=["E001"], confidence=0.4)])
            audit = AuditOutput(results=[AuditResult(claim_id="C001", status=AuditStatus.UNCERTAIN,
                                                     rationale="Insufficient.")])
            researcher = FakeAdapter(research)
            result = Orchestrator(root, config, researcher, FakeAdapter(audit)).run("Is it certain?", [source])
        self.assertEqual(researcher.calls, 1)   # one round only, whatever the setting says
        self.assertIn("BUDGET_EXHAUSTED", {reason.value for reason in result.escalation.reasons})


class ProviderTypo(unittest.TestCase):
    def test_unknown_provider_fails_when_the_config_loads(self):
        role = {**OLLAMA, "provider": "Ollama"}
        try:
            config = AppConfig.model_validate({"researcher": role, "verifier": OLLAMA})
        except ValidationError:
            return
        _adapter(config.researcher)   # was: loads fine, then "unsupported provider" at the first run


if __name__ == "__main__":
    unittest.main()
