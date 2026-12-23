import importlib.util
import sqlite3
import tempfile
import unittest
import hashlib
from pathlib import Path

from neuron_workbench.models import AuditResult, AuditStatus, Claim, MemoryRecord, MemoryType, ProvisionalFinding
from neuron_workbench.pending import PendingQueue
from acceptance_fixtures import fixture_approval

# The public core (see public/MANIFEST.txt) ships without the desktop app.
HAS_UI = importlib.util.find_spec("neuron_workbench.ui") is not None


def finding(claim_id="C001", status=AuditStatus.PASS):
    claim = Claim(claim_id=claim_id, statement=f"The value for {claim_id} is 42.", source_ids=["S001"],
                  evidence_ids=["E001"], confidence=0.8)
    record = MemoryRecord(id=f"MEM-{claim_id}", type=MemoryType.FINDING, statement=claim.statement,
                          why="Quoted directly.", project="default", source_run_id="RUN-1",
                          source_claim_id=claim_id,
                          provenance={"S001": {"content_hash": hashlib.sha256(claim.statement.encode()).hexdigest()}},
                          confidence=0.8, importance=0.5)
    return ProvisionalFinding(claim=claim, audit=AuditResult(claim_id=claim_id, status=status,
                                                              rationale="Quoted directly.")), record


class PendingQueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name)
        self.queue = PendingQueue(self.data / "pending.db")
        self.memory = self.data / "neuron.db"

    def tearDown(self):
        self.queue.close()
        self.tmp.cleanup()

    def memory_ids(self):
        if not self.memory.exists():
            return []
        connection = sqlite3.connect(self.memory)
        try:
            return [row[0] for row in connection.execute("SELECT id FROM memory ORDER BY id")]
        finally:
            connection.close()

    def approve(self, memory_id):
        row = self.queue._pending_row(memory_id)
        f = ProvisionalFinding.model_validate_json(row["finding_json"])
        r = MemoryRecord.model_validate_json(row["record_json"])
        # Sources use the complete normalized Provenance representation.
        from neuron_workbench.models import Provenance
        r.provenance = {key: Provenance.model_validate(value).model_dump(mode="json")
                        for key, value in r.provenance.items()}
        self.queue.connection.execute("UPDATE pending SET record_json=? WHERE memory_id=?", (r.model_dump_json(), memory_id))
        self.queue.connection.commit()
        a = fixture_approval(f, r, self.data / "runs", self.memory)
        self.queue.approve(memory_id, self.memory, approval=a)

    def test_decisions_are_counted_for_the_day_and_in_total(self):
        for claim_id in ("C001", "C002", "C003"):
            self.queue.add(*finding(claim_id))
        self.queue.reject("MEM-C001")
        self.queue.reject("MEM-C002")
        self.queue.connection.execute("UPDATE pending SET decided_at = '2000-01-01T00:00:00+00:00'"
                                      " WHERE memory_id = 'MEM-C001'")
        self.assertEqual(self.queue.decided_since("2020-01-01T00:00:00+00:00"), (0, 1, 2))
        self.assertEqual(self.queue.count(), 1)

    @unittest.skipUnless(HAS_UI, "desktop app not in this build")
    def test_review_details_show_the_effect_size_and_the_cited_quotes(self):
        import json
        from neuron_workbench.ui import review_details
        self.queue.add(*finding("C001"))
        run = self.data / "runs" / "RUN-1"
        run.mkdir(parents=True)
        quote = "the value rose to 42 (odds ratio 1.4, 95% CI 1.1 to 1.8)"
        (run / "evidence.json").write_text(json.dumps([{"evidence_id": "E001", "source_id": "S001",
                                                        "quotation": quote}]), encoding="utf-8")
        text = review_details(self.queue._pending_row("MEM-C001"), self.data / "runs")
        self.assertIn("Effect size: odds ratio 1.4, 95% CI 1.1 to 1.8  (read from the quote", text)
        self.assertIn(f"“{quote}”", text)
        (run / "evidence.json").write_text(json.dumps([{"evidence_id": "E001", "source_id": "S001",
                                                        "quotation": "the value rose"}]), encoding="utf-8")
        # No effect size: no line at all, so the detail never repeats the same "none" under every finding.
        text = review_details(self.queue._pending_row("MEM-C001"), self.data / "runs")
        self.assertNotIn("Effect size", text)
        self.assertIn("“the value rose”", text)

    @unittest.skipUnless(HAS_UI, "desktop app not in this build")
    def test_review_details_show_a_held_contradiction_side_by_side(self):
        import json
        from neuron_workbench.ui import review_details
        self.queue.add(*finding("C001"))
        run = self.data / "runs" / "RUN-1"
        run.mkdir(parents=True)
        (run / "evidence.json").write_text(json.dumps([
            {"evidence_id": "E001", "source_id": "S001", "quotation": "the value is 42"},
            {"evidence_id": "E002", "source_id": "S001", "quotation": "the value is 7"}]), encoding="utf-8")
        (run / "claims.json").write_text(json.dumps([
            {"claim_id": "C001", "statement": "The value is 42.", "evidence_ids": ["E001"]},
            {"claim_id": "C002", "statement": "The value is 7.", "evidence_ids": ["E002"]}]), encoding="utf-8")
        (run / "audit.json").write_text(json.dumps({"results": [
            {"claim_id": "C001", "status": "PASS", "rationale": "quoted"},
            {"claim_id": "C002", "status": "UNCERTAIN", "rationale": "conflicts with E001",
             "contradictory_evidence_ids": ["E001"], "escalation_reasons": ["CONFLICTING_EVIDENCE"]}]}), encoding="utf-8")
        text = review_details(self.queue._pending_row("MEM-C001"), self.data / "runs")
        self.assertIn("HELD", text)
        self.assertIn("THIS FINDING C001 (PASS): The value is 42.", text)
        self.assertIn("CONFLICTS WITH C002 (UNCERTAIN): The value is 7.", text)
        self.assertIn("against: “the value is 42”", text)

    def test_queued_findings_do_not_reach_memory_until_approved(self):
        self.queue.add(*finding("C001"))
        self.queue.add(*finding("C002"))
        self.assertEqual(self.queue.count(), 2)
        self.assertEqual(self.memory_ids(), [])
        self.approve("MEM-C001")
        self.assertEqual(self.memory_ids(), ["MEM-C001"])
        self.assertEqual([row["memory_id"] for row in self.queue.pending()], ["MEM-C002"])

    def test_approval_records_who_and_when(self):
        self.queue.add(*finding())
        self.approve("MEM-C001")
        row = self.queue.connection.execute("SELECT status, decided_by, decided_at FROM pending").fetchone()
        self.assertEqual((row["status"], row["decided_by"]), ("APPROVED", "fixture owner"))
        self.assertTrue(row["decided_at"])

    def test_rejected_findings_never_reach_memory_and_are_kept_as_history(self):
        self.queue.add(*finding())
        self.queue.reject("MEM-C001")
        self.assertEqual(self.queue.count(), 0)
        self.assertEqual(self.memory_ids(), [])
        with self.assertRaises(ValueError):
            self.queue.approve("MEM-C001", self.memory)
        self.assertEqual(self.queue.connection.execute("SELECT status FROM pending").fetchone()[0], "REJECTED")

    def test_each_finding_is_decided_once(self):
        self.queue.add(*finding())
        self.approve("MEM-C001")
        for decide in (lambda: self.queue.approve("MEM-C001", self.memory), lambda: self.queue.reject("MEM-C001")):
            with self.assertRaises(ValueError):
                decide()
        self.assertEqual(self.memory_ids(), ["MEM-C001"])

    def test_only_verifier_passed_findings_can_be_queued(self):
        for status in (AuditStatus.FAIL, AuditStatus.UNCERTAIN):
            with self.assertRaises(ValueError):
                self.queue.add(*finding(status=status))
        self.assertEqual(self.queue.count(), 0)

    def test_pending_can_be_filtered_to_one_paper_run(self):
        first, first_record = finding("C001")
        second, second_record = finding("C002")
        self.queue.add(first, first_record.model_copy(update={"source_run_id": "RUN-A"}))
        self.queue.add(second, second_record.model_copy(update={"source_run_id": "RUN-B"}))
        self.assertEqual([r["memory_id"] for r in self.queue.pending(run_id="RUN-B")], ["MEM-C002"])
        self.assertEqual(len(self.queue.pending()), 2)

    def test_models_are_recorded_and_decisions_are_scored_per_verifier(self):
        for claim_id, verifier in (("C001", "qwen"), ("C002", "qwen"), ("C003", "llama")):
            self.queue.add(*finding(claim_id), researcher_model="qwen", verifier_model=verifier)
        row = self.queue.pending()[0]
        self.assertEqual((row["researcher_model"], row["verifier_model"]), ("qwen", "qwen"))
        self.approve("MEM-C001")
        self.queue.reject("MEM-C002")
        self.approve("MEM-C003")
        card = {r["verifier_model"]: (r["approved"], r["rejected"]) for r in self.queue.scorecard()}
        self.assertEqual(card, {"llama": (1, 0), "qwen": (1, 1)})

    def test_a_queue_from_the_first_release_gains_the_model_columns(self):
        old = sqlite3.connect(self.data / "old.db")
        old.execute("CREATE TABLE pending (memory_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, claim_id TEXT NOT NULL,"
                    " statement TEXT NOT NULL, why TEXT NOT NULL, finding_json TEXT NOT NULL, record_json TEXT NOT NULL,"
                    " status TEXT NOT NULL DEFAULT 'PENDING', queued_at TEXT NOT NULL, decided_at TEXT, decided_by TEXT)")
        old.commit()
        old.close()
        upgraded = PendingQueue(self.data / "old.db")
        upgraded.add(*finding(), verifier_model="qwen")
        self.assertEqual(upgraded.pending()[0]["verifier_model"], "qwen")
        upgraded.close()

    def test_unknown_finding_cannot_be_approved(self):
        with self.assertRaises(ValueError):
            self.queue.approve("MEM-NOPE", self.memory)


if __name__ == "__main__":
    unittest.main()
