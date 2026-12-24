import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from neuron_workbench.capabilities import ORCHESTRATOR_CAPABILITIES
from neuron_workbench.cli import build_memory_parser, build_parser, main
from neuron_workbench.config import default_config_path
from neuron_workbench.models import (
    EpistemicStatus, KnowledgeRecord, KnowledgeRecordType, KnowledgeRelationship,
    KnowledgeRelationshipType, VerificationState,
)
from neuron_workbench.storage.memory import MemoryStore


class CliTests(unittest.TestCase):
    def test_sources_are_required(self):
        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["question"])

    def test_memory_promotion_defaults_off(self):
        args = build_parser().parse_args(["question", "--sources", "sources.json"])
        self.assertFalse(args.promote_memory)

    def test_sources_interface_is_unchanged(self):
        args = build_parser().parse_args(["question", "--sources", "sources.json"])
        self.assertEqual(str(args.sources), "sources.json")
        self.assertIsNone(args.text)
        self.assertIsNone(args.url)

    def test_text_and_url_modes_are_supported(self):
        text_args = build_parser().parse_args(["question", "--text", "source body"])
        url_args = build_parser().parse_args(["question", "--url", "https://example.test"])
        self.assertEqual(text_args.text, "source body")
        self.assertEqual(url_args.url, "https://example.test")

    def test_source_modes_are_mutually_exclusive(self):
        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args([
                "question", "--sources", "sources.json", "--text", "source body"
            ])

    def test_memory_parser_supports_show_and_search(self):
        show = build_memory_parser().parse_args(["show", "K001"])
        search = build_memory_parser().parse_args(["search", "alpha", "--type", "CLAIM"])
        deps = build_memory_parser().parse_args(["deps", "K001"])
        contradictions = build_memory_parser().parse_args(["contradictions", "K001"])
        self.assertEqual(show.stable_id, "K001")
        self.assertEqual(search.type, "CLAIM")
        self.assertEqual(deps.stable_id, "K001")
        self.assertEqual(contradictions.stable_id, "K001")

    def test_memory_show_and_search_are_read_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database = root / "data" / "neuron.db"
            store = MemoryStore(database, ORCHESTRATOR_CAPABILITIES)
            store.add_knowledge_record(KnowledgeRecord(
                stable_id="K001", record_type=KnowledgeRecordType.CLAIM,
                epistemic_status=EpistemicStatus.OBSERVED,
                verification_state=VerificationState.ACCEPTED,
                statement="Alpha observation", source_refs=["S001"],
                evidence_refs=["E001"], verification_ref="AUDIT-1",
            ))
            store.close()

            output = io.StringIO()
            with patch("neuron_workbench.cli.Path.cwd", return_value=root), patch("sys.stdout", output):
                self.assertEqual(main(["memory", "show", "K001"]), 0)
            self.assertEqual(json.loads(output.getvalue())["stable_id"], "K001")

            output = io.StringIO()
            with patch("neuron_workbench.cli.Path.cwd", return_value=root), patch("sys.stdout", output):
                self.assertEqual(main(["memory", "search", "Alpha"]), 0)
            self.assertEqual(json.loads(output.getvalue())[0]["stable_id"], "K001")

    def test_memory_dependency_and_contradiction_commands_are_read_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database = root / "data" / "neuron.db"
            store = MemoryStore(database, ORCHESTRATOR_CAPABILITIES)
            for stable_id in ("ROOT", "H1", "C1"):
                store.add_knowledge_record(KnowledgeRecord(
                    stable_id=stable_id, record_type=KnowledgeRecordType.HYPOTHESIS,
                    epistemic_status=EpistemicStatus.HYPOTHESIS,
                    verification_state=VerificationState.CANDIDATE,
                    statement=f"Record {stable_id}", producing_run_id="RUN-1",
                ))
            store.add_knowledge_relationship(KnowledgeRelationship(
                stable_id="D1", source_record_id="H1", target_record_id="ROOT",
                relationship_type=KnowledgeRelationshipType.DEPENDS_ON,
                provenance={"test": "cli"},
            ))
            store.add_knowledge_relationship(KnowledgeRelationship(
                stable_id="C2", source_record_id="C1", target_record_id="ROOT",
                relationship_type=KnowledgeRelationshipType.CONTRADICTS,
                provenance={"test": "cli"},
            ))
            store.close()

            output = io.StringIO()
            with patch("neuron_workbench.cli.Path.cwd", return_value=root), patch("sys.stdout", output):
                self.assertEqual(main(["memory", "deps", "ROOT"]), 0)
            deps = json.loads(output.getvalue())
            self.assertEqual(deps["dependents"][0]["source_record_id"], "H1")
            self.assertEqual(deps["dependents"][0]["target_record_id"], "ROOT")

            output = io.StringIO()
            with patch("neuron_workbench.cli.Path.cwd", return_value=root), patch("sys.stdout", output):
                self.assertEqual(main(["memory", "contradictions", "ROOT"]), 0)
            contradictions = json.loads(output.getvalue())["contradictions"]
            self.assertEqual(contradictions[0]["source_record_id"], "C1")
            self.assertEqual(contradictions[0]["provenance"], {"test": "cli"})

            reopened = MemoryStore(database, ORCHESTRATOR_CAPABILITIES, initialize=False)
            self.assertEqual(reopened.get_knowledge_record("ROOT").statement, "Record ROOT")
            reopened.close()


    def test_memory_commands_use_the_configured_database_like_the_desktop(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "config").mkdir()
            endpoint = 'provider = "ollama"\nendpoint = "http://127.0.0.1:11434"\nmodel = "m"\n'
            (root / "config" / "models.toml").write_text(
                f'[researcher]\n{endpoint}[verifier]\n{endpoint}[paths]\ndatabase = "owner/memory.db"\n',
                encoding="utf-8")
            for path, statement in ((root / "owner" / "memory.db", "Configured"),
                                    (root / "data" / "neuron.db", "Default")):
                store = MemoryStore(path, ORCHESTRATOR_CAPABILITIES)
                store.add_knowledge_record(KnowledgeRecord(
                    stable_id="K001", record_type=KnowledgeRecordType.CLAIM,
                    epistemic_status=EpistemicStatus.OBSERVED,
                    verification_state=VerificationState.ACCEPTED,
                    statement=statement, source_refs=["S001"],
                    evidence_refs=["E001"], verification_ref="AUDIT-1",
                ))
                store.close()
            for argv, expected in ((["memory", "show", "K001"], "Configured"),
                                   (["memory", "show", "K001", "--database", "data/neuron.db"], "Default"),
                                   (["memory", "show", "K001", "--config", "config/absent.toml"], "Default")):
                with self.subTest(argv=argv):
                    output = io.StringIO()
                    with patch("neuron_workbench.cli.Path.cwd", return_value=root), patch("sys.stdout", output):
                        self.assertEqual(main(argv), 0)
                    self.assertEqual(json.loads(output.getvalue())["statement"], expected)

    def test_run_defaults_to_the_desktop_config_when_present(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertEqual(default_config_path(root), Path("config/models.example.toml"))
            (root / "config").mkdir()
            (root / "config" / "models.toml").write_text("", encoding="utf-8")
            self.assertEqual(default_config_path(root), Path("config/models.toml"))
        self.assertIsNone(build_parser().parse_args(["q", "--sources", "s.json"]).config)

    def test_run_finds_settings_at_the_top_of_a_checkout_without_a_config_folder(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "models.example.toml").write_text("", encoding="utf-8")
            self.assertEqual(default_config_path(root), Path("models.example.toml"))
            (root / "models.toml").write_text("", encoding="utf-8")
            self.assertEqual(default_config_path(root), Path("models.toml"))
            (root / "config").mkdir()   # the full app's layout always wins
            (root / "config" / "models.example.toml").write_text("", encoding="utf-8")
            self.assertEqual(default_config_path(root), Path("config/models.example.toml"))

if __name__ == "__main__":
    unittest.main()
