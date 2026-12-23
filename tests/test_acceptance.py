import hashlib
import json
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from unittest.mock import patch
from pathlib import Path

from neuron_workbench.acceptance import PromotionApproval, accept, inspect_run
from neuron_workbench.models import Provenance, MemoryRecord, ProvisionalFinding
from neuron_workbench.pending import PendingQueue, APPROVAL_CAPABILITIES
from neuron_workbench.storage.memory import MemoryStore
from acceptance_fixtures import fixture_approval
from test_pending import finding


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.f, self.r = finding()
        self.r.provenance = {k: Provenance.model_validate(v).model_dump(mode="json") for k, v in self.r.provenance.items()}
        self.destination = self.root / "memory.db"
        self.approval = fixture_approval(self.f, self.r, self.root / "runs", self.destination)
        self.run = self.approval.run_path

    def tearDown(self):
        self.tmp.cleanup()

    def events(self):
        return [json.loads(line) for line in (self.run / "events.jsonl").read_text().splitlines()]

    def save_events(self, events):
        (self.run / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")

    def add_failed_sibling(self, escalated, conflicting=False):
        """The same run also holds a claim the verifier failed, escalated as `escalated` claim ids
        (with conflicting evidence against it when `conflicting`)."""
        def edit(name, change):
            document = json.loads((self.run / name).read_text())
            change(document)
            (self.run / name).write_text(json.dumps(document), encoding="utf-8")
        statement = self.f.claim.statement
        edit("claims.json", lambda claims: claims.append({**claims[0], "claim_id": "C002", "evidence_ids": ["E002"]}))
        edit("evidence.json", lambda items: items.append({**items[0], "evidence_id": "E002", "quotation": statement}))
        edit("audit.json", lambda audit: audit["results"].append(
            {"claim_id": "C002", "status": "FAIL", "rationale": "overstated",
             "contradictory_evidence_ids": ["E001"] if conflicting else [],
             "escalation_reasons": ["CONFLICTING_EVIDENCE"] if conflicting else ["LOW_CONFIDENCE"]}))
        edit("run.json", lambda run: run.update(escalation={"requested": True, "reasons": ["LOW_CONFIDENCE"],
                                                            "claim_ids": escalated}))

    def test_a_failed_sibling_claim_does_not_block_a_passed_finding(self):
        self.add_failed_sibling(["C002"])
        self.assertIn("model_identities", inspect_run(self.run, self.f, self.r))
        accept(self.f, self.r, self.run, self.destination, reviewer="owner", criterion="exactly quoted",
               identity_evidence="checked digests")

    def test_a_contradiction_in_the_paper_holds_the_finding_until_the_owner_resolves_it(self):
        self.add_failed_sibling(["C002"], conflicting=True)
        self.assertEqual(inspect_run(self.run, self.f, self.r)["contradicted_siblings"], ["C002"])
        for empty in ("", "   "):
            with self.assertRaisesRegex(ValueError, "held: claims C002"):
                accept(self.f, self.r, self.run, self.destination, reviewer="owner", criterion="exactly quoted",
                       identity_evidence="checked digests", contradiction_resolution=empty)
        approval = accept(self.f, self.r, self.run, self.destination, reviewer="owner", criterion="exactly quoted",
                          identity_evidence="checked digests",
                          contradiction_resolution="C002 overstates it; this one matches the table")
        self.assertEqual(approval.document["contradiction_resolution"], "C002 overstates it; this one matches the table")
        store = MemoryStore(self.destination, APPROVAL_CAPABILITIES)
        try:
            store.promote(self.f, self.r, approval=approval)
        finally:
            store.close()

    def test_an_escalation_of_this_claim_still_blocks_it(self):
        self.add_failed_sibling(["C001", "C002"])
        with self.assertRaisesRegex(ValueError, "escalation of this claim"):
            inspect_run(self.run, self.f, self.r)

    def test_an_escalation_naming_no_claim_blocks_every_finding(self):
        for named in ([], None):
            with self.subTest(claim_ids=named):
                self.add_failed_sibling(named)
                with self.assertRaisesRegex(ValueError, "escalation of this claim"):
                    inspect_run(self.run, self.f, self.r)
                self.tmp.cleanup()
                self.setUp()

    def test_complete_review_inserts_finding_and_acceptance_together(self):
        store = MemoryStore(self.destination, APPROVAL_CAPABILITIES)
        try:
            store.promote(self.f, self.r, approval=self.approval)
            store.promote(self.f, self.r, approval=self.approval)  # interrupted queue decision recovery
            self.assertEqual(store.connection.execute("SELECT COUNT(*) FROM memory").fetchone()[0], 1)
            receipt = json.loads(store.connection.execute("SELECT approval_json FROM memory_acceptance").fetchone()[0])
            self.assertEqual(receipt, self.approval.document)
        finally:
            store.close()

    def test_document_reads_are_detached_and_public_replacement_is_frozen(self):
        issued = json.loads(json.dumps(self.approval.document))
        self.assertIsInstance(issued, dict)
        self.assertEqual(json.loads(json.dumps(issued)), issued)
        for field in issued:
            for remove in (False, True):
                with self.subTest(field=field, remove=remove):
                    exposed = self.approval.document
                    if remove:
                        exposed.pop(field)
                    else:
                        exposed[field] = "changed after review"
                    self.assertEqual(self.approval.document, issued)
                    self.approval.validate(self.f, self.r, self.destination)
        with self.assertRaises(FrozenInstanceError):
            self.approval.document = {"reviewer": "replacement reviewer"}

    def test_reconstructed_document_changes_are_rejected_before_persistence(self):
        issued = json.loads(json.dumps(self.approval.document))
        store = MemoryStore(self.destination, APPROVAL_CAPABILITIES)
        try:
            for field in issued:
                for remove in (False, True):
                    with self.subTest(field=field, remove=remove):
                        changed = self.approval.document
                        if remove:
                            changed.pop(field)
                        else:
                            changed[field] = "changed after review"
                        replacement = replace(self.approval, document=changed)
                        with self.assertRaisesRegex(ValueError, "issued acceptance document changed"):
                            store.promote(self.f, self.r, approval=replacement)
                        self.assertEqual(store.connection.execute("SELECT COUNT(*) FROM memory").fetchone()[0], 0)
                        self.assertEqual(store.connection.execute("SELECT COUNT(*) FROM memory_acceptance").fetchone()[0], 0)
            unchanged = replace(self.approval, document=issued)
            store.promote(self.f, self.r, approval=unchanged)
            store.promote(self.f, self.r, approval=unchanged)
            receipt = json.loads(store.connection.execute("SELECT approval_json FROM memory_acceptance").fetchone()[0])
            self.assertEqual(receipt, issued)
            self.assertEqual(store.connection.execute("SELECT COUNT(*) FROM memory_acceptance").fetchone()[0], 1)
        finally:
            store.close()

    def test_nested_metadata_reads_cannot_change_the_issued_receipt(self):
        events = self.events()
        events[1]["model_identity"]["installation"] = {"files": [{"path": "protected/model"}]}
        self.save_events(events)
        approval = accept(self.f, self.r, self.run, self.destination, reviewer="owner",
                          criterion="reviewed fixture", identity_evidence="protected fixture source")
        issued = json.loads(json.dumps(approval.document))
        exposed = approval.document
        exposed["inspection"]["model_identities"]["researcher"]["installation"]["files"][0]["path"] = "unreviewed/model"
        exposed["inspection"]["model_identities"]["researcher"]["installation"]["files"].append({"path": "extra"})
        exposed["inspection"]["artifact_hashes"].clear()
        self.assertEqual(approval.document, issued)
        store = MemoryStore(self.destination, APPROVAL_CAPABILITIES)
        try:
            store.promote(self.f, self.r, approval=approval)
            receipt = json.loads(store.connection.execute("SELECT approval_json FROM memory_acceptance").fetchone()[0])
            self.assertEqual(receipt, issued)
        finally:
            store.close()

    def test_nested_and_added_document_content_cannot_be_rebound(self):
        changes = []
        changed = self.approval.document
        changed["inspection"]["model_identities"]["researcher"]["source"] = "unreviewed identity source"
        changes.append(changed)
        changed = self.approval.document
        changed["inspection"]["artifact_hashes"].pop("events.jsonl")
        changes.append(changed)
        changed = self.approval.document
        changed["inspection"]["model_identities"]["researcher"] = {}
        changes.append(changed)
        changed = self.approval.document
        changed["extra_attestation"] = {"reviewed": ["unreviewed addition"]}
        changes.append(changed)
        for changed in changes:
            with self.subTest(document=changed), self.assertRaisesRegex(ValueError, "issued acceptance document changed"):
                replace(self.approval, document=changed).validate(self.f, self.r, self.destination)

    def test_edit_after_validation_cannot_change_persisted_acceptance(self):
        issued = json.loads(json.dumps(self.approval.document))
        original_validate = PromotionApproval.validate

        def validate_and_edit(approval, finding, record, destination):
            original_validate(approval, finding, record, destination)
            exposed = approval.document
            exposed["reviewer"] = "replacement reviewer"
            exposed["criterion"] = "unreviewed criterion"
            exposed["identity_evidence"] = "unreviewed identity source"
            exposed["accepted_at"] = "unreviewed timestamp"
            exposed["inspection"]["model_identities"].clear()

        store = MemoryStore(self.destination, APPROVAL_CAPABILITIES)
        try:
            with patch.object(PromotionApproval, "validate", validate_and_edit):
                store.promote(self.f, self.r, approval=self.approval)
            receipt = json.loads(store.connection.execute("SELECT approval_json FROM memory_acceptance").fetchone()[0])
            self.assertEqual(receipt, issued)
        finally:
            store.close()

    def test_storage_and_queue_have_no_boolean_or_direct_promotion_bypass(self):
        queue = PendingQueue(self.root / "pending.db")
        try:
            queue.add(self.f, self.r)
            with self.assertRaisesRegex(ValueError, "human acceptance"):
                queue.approve(self.r.id, self.destination)
            self.assertEqual(queue.count(), 1)
            queue.approve(self.r.id, self.destination, approval=self.approval)
            self.assertEqual(queue.count(), 0)
        finally:
            queue.close()

    def test_approval_cannot_be_reused_for_another_payload_or_destination(self):
        for changed, destination in ((self.r.model_copy(update={"statement": "Changed assertion"}), self.destination),
                                     (self.r, self.root / "other.db")):
            with self.subTest(destination=destination), self.assertRaisesRegex(ValueError, "different payload"):
                self.approval.validate(self.f, changed, destination)

    def test_editing_a_reviewed_artifact_invalidates_approval(self):
        path = self.run / "task.json"
        path.write_text(path.read_text() + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.approval.validate(self.f, self.r, self.destination)

    def test_missing_zero_derived_inconsistent_and_crossed_metrics_are_rejected(self):
        original = self.events()
        mutations = [("input_tokens", None), ("output_tokens", 0), ("total_tokens_basis", "derived"),
                     ("total_tokens", 16), ("call_id", "wrong-call"), ("model_identity", None)]
        for key, value in mutations:
            events = json.loads(json.dumps(original))
            events[1][key] = value
            self.save_events(events)
            with self.subTest(key=key), self.assertRaises(ValueError):
                inspect_run(self.run, self.f, self.r)
        self.save_events(original)

    def test_same_weights_or_family_and_unknown_identity_are_not_independence(self):
        original = self.events()
        for field in ("digest", "family"):
            events = json.loads(json.dumps(original))
            events[4]["model_identity"][field] = events[1]["model_identity"][field]
            self.save_events(events)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "distinct weights"):
                inspect_run(self.run, self.f, self.r)

    def test_extra_calls_and_out_of_order_calls_are_rejected(self):
        original = self.events()
        for events in (original + [original[0]], original[3:] + original[:3],
                       [original[0], original[2], original[1], *original[3:]]):
            self.save_events(events)
            with self.assertRaises(ValueError):
                inspect_run(self.run, self.f, self.r)

    def test_truth_review_and_identity_source_are_separate_required_human_fields(self):
        with self.assertRaisesRegex(ValueError, "human reviewer"):
            accept(self.f, self.r, self.run, self.destination, reviewer="owner", criterion="", identity_evidence="")

    def test_matching_unreceipted_memory_is_not_silently_adopted(self):
        from acceptance_fixtures import seed_legacy_memory
        store = MemoryStore(self.destination, APPROVAL_CAPABILITIES)
        try:
            seed_legacy_memory(store, self.f, self.r)
            with self.assertRaises(Exception):
                store.promote(self.f, self.r, approval=self.approval)
            self.assertEqual(store.connection.execute("SELECT COUNT(*) FROM memory_acceptance").fetchone()[0], 0)
        finally:
            store.close()
