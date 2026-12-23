import json
import tempfile
import unittest
from pathlib import Path

from neuron_workbench.config import AppConfig
from neuron_workbench.models import (AuditOutput, AuditResult, AuditStatus, Claim, Evidence, Provenance,
                                     ResearchOutput, Source)
from neuron_workbench.orchestrator import Orchestrator
from neuron_workbench.pending import PendingQueue
from neuron_workbench.quote_check import check_quotes, quote_in_source

TEXT = ("We find that concept drift degrades deployed classifiers by 12% within “six months”, "
        "while retraining—every two weeks—recovers most of the loss.")


def source(text=TEXT):
    return Source(source_id="S001", title="Drift", content=text,
                  provenance=Provenance(content_hash="x", url="https://example.org"))


def research(*quotes):
    evidence = [Evidence(evidence_id=f"E{i}", source_id="S001", quotation=q) for i, q in enumerate(quotes, 1)]
    return ResearchOutput(evidence=evidence, claims=[Claim(
        claim_id="C001", statement="Drift hurts classifiers.", source_ids=["S001"],
        evidence_ids=[e.evidence_id for e in evidence], confidence=0.8)])


def passed():
    return AuditOutput(results=[AuditResult(claim_id="C001", status=AuditStatus.PASS, rationale="Quoted.")])


class QuoteMatchingTests(unittest.TestCase):
    def test_real_quotes_match_despite_case_spacing_and_typography(self):
        for quote in ("concept drift degrades deployed classifiers by 12%",
                      "Concept   DRIFT degrades\ndeployed classifiers",
                      'within "six months"',
                      "retraining-every two weeks-recovers",
                      "concept drift degrades ... recovers most of the loss",
                      "We find that … six months"):
            self.assertTrue(quote_in_source(quote, TEXT), quote)

    def test_invented_or_altered_quotes_do_not_match(self):
        for quote in ("concept drift degrades deployed classifiers by 21%",   # changed number
                      "concept drift improves deployed classifiers",           # changed meaning
                      "recovers most of the loss ... concept drift degrades",  # fragments out of order
                      "...", "   ",
                      "the", "a", "by the",                                    # too short to prove a quote
                      "concept drift degrades ... the"):                       # padded with one common word
            self.assertFalse(quote_in_source(quote, TEXT), quote)


class QuoteCheckTests(unittest.TestCase):
    def test_pass_with_an_invented_quote_becomes_fail(self):
        audit, misses = check_quotes(research("concept drift degrades", "accuracy fell by 40%"), [source()], passed())
        result = audit.results[0]
        self.assertEqual(result.status, AuditStatus.FAIL)
        self.assertIn("E2", result.rationale)
        self.assertIn("Verifier had said PASS", result.rationale)
        self.assertEqual(misses, [("C001", "E2")])

    def test_pass_with_real_quotes_stays_pass(self):
        audit, misses = check_quotes(research("concept drift degrades"), [source()], passed())
        self.assertEqual((audit.results[0].status, misses), (AuditStatus.PASS, []))

    def test_quote_attributed_to_another_source_fails(self):
        claims = research("concept drift degrades")
        claims.evidence[0] = claims.evidence[0].model_copy(update={"source_id": "S999"})
        audit, _ = check_quotes(claims, [source()], passed())
        self.assertEqual(audit.results[0].status, AuditStatus.FAIL)

    def test_fail_and_uncertain_are_left_alone(self):
        for status in (AuditStatus.FAIL, AuditStatus.UNCERTAIN):
            audit = AuditOutput(results=[AuditResult(claim_id="C001", status=status, rationale="r")])
            checked, misses = check_quotes(research("not in the text"), [source()], audit)
            self.assertEqual((checked.results[0].status, misses), (status, []))


class FakeAdapter:
    def __init__(self, output):
        self.output = output

    def generate(self, system, user, response_model):
        return self.output


class QuoteCheckInTheLoopTests(unittest.TestCase):
    def test_invented_quote_never_reaches_the_review_queue(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "prompts").mkdir()
            for role in ("researcher", "verifier"):
                (root / "prompts" / f"{role}.md").write_text(role, encoding="utf-8")
            endpoint = {"provider": "ollama", "endpoint": "http://127.0.0.1:11434", "model": "m"}
            config = AppConfig.model_validate({"researcher": endpoint, "verifier": endpoint})
            run = Orchestrator(root, config, FakeAdapter(research("accuracy fell by 40%")),
                               FakeAdapter(passed())).run("q", [source()], queue_findings=True)
            folder = root / "runs" / run.run_id
            audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
            self.assertEqual(audit["results"][0]["status"], "FAIL")
            self.assertIn("QUOTE_CHECK_FAILED", (folder / "events.jsonl").read_text(encoding="utf-8"))
            queue = PendingQueue(root / "data" / "pending.db")
            self.assertEqual(queue.count(), 0)
            queue.close()


if __name__ == "__main__":
    unittest.main()
