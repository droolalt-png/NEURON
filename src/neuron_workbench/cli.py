from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from pydantic import TypeAdapter

from .adapters import LlamaCppAdapter, OllamaAdapter
from .capabilities import ORCHESTRATOR_CAPABILITIES
from .config import AppConfig, ModelEndpoint, database_path, default_config_path, load_config
from .identity import attach_identity, verify_identity
from .ingestion import StaticUrlFetcher, ingest_pasted_text, write_ingestion_sidecar
from .models import KnowledgeRecordType, Source, VerificationState
from .orchestrator import Orchestrator
from .storage.memory import MemoryStore
from .retrieval import compile_evidence


def _adapter(settings: ModelEndpoint):
    if settings.provider == "llamacpp":
        return LlamaCppAdapter(settings.endpoint, settings.model, settings.timeout_seconds,
                               max_output_tokens=settings.max_output_tokens, lora_id=settings.lora_id)
    if settings.provider == "ollama":
        return OllamaAdapter(settings.endpoint, settings.model, settings.timeout_seconds,
                             max_output_tokens=settings.max_output_tokens, api=settings.api,
                             context_tokens=settings.context_tokens, think=settings.think,
                             load_timeout_seconds=settings.load_timeout_seconds)
    raise ValueError(f"unsupported provider: {settings.provider}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Neuron Workbench local research control plane")
    parser.add_argument("question", help="Research question")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--sources", type=Path,
                              help="JSON file containing structured Source records")
    source_group.add_argument("--text", help="Pasted source text")
    source_group.add_argument("--url", help="Static HTTP/HTTPS source URL")
    parser.add_argument("--config", type=Path,
                        help="default: config/models.toml if present (as the desktop), else config/models.example.toml; "
                             "without a config folder, models.toml or models.example.toml here")
    parser.add_argument("--project", default="default")
    parser.add_argument("--promote-memory", action="store_true",
                        help="Queue verifier-PASS findings for owner approval (REVIEW in the app); "
                             "nothing reaches memory until approved")
    parser.add_argument("--require-identity", action="store_true",
                        help="refuse to run unless the model files and llama-server are pinned and proven (identity.py)")
    parser.add_argument("--focused-evidence", action="store_true",
                        help="Research selected passages; verify against complete original sources")
    parser.add_argument("--sentence-citations", action="store_true",
                        help="Resolve researcher sentence IDs to exact quotes before verification")
    parser.add_argument("--lean-sources", action="store_true",
                        help="Leave provenance metadata out of model prompts (run files keep it)")
    parser.add_argument("--span-checker", action="store_true",
                        help="Verifier reads each quotation with one neighbouring sentence per side, not whole sources")
    parser.add_argument("--lean-checker", action="store_true",
                        help="Fail claims whose quote is not in the source before the verifier; send it only claims "
                             "with their own evidence and ask for short rationales")
    parser.add_argument("--preview-evidence", action="store_true",
                        help="Print a retrieval packet without invoking models or writing run/memory data")
    return parser


def build_memory_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect persistent Neuron knowledge")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--database", type=Path,
                        help="default: paths.database from --config, as the desktop resolves it")
    common.add_argument("--config", type=Path,
                        help="used only to find the database (default: as for a run; "
                             "data/neuron.db when the file does not exist)")
    commands = parser.add_subparsers(dest="memory_command", required=True)
    show = commands.add_parser("show", parents=[common], help="Show a record, relationships, and residuals")
    show.add_argument("stable_id")
    search = commands.add_parser("search", parents=[common], help="Search knowledge record text")
    search.add_argument("query")
    search.add_argument("--type", choices=[item.value for item in KnowledgeRecordType])
    search.add_argument("--state", choices=[item.value for item in VerificationState])
    search.add_argument("--limit", type=int, default=10)
    deps = commands.add_parser("deps", parents=[common], help="Show transitive dependencies and dependents")
    deps.add_argument("stable_id")
    contradictions = commands.add_parser("contradictions", parents=[common], help="Show direct contradictions")
    contradictions.add_argument("stable_id")
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "memory":
        return _memory_main(arguments[1:])
    args = build_parser().parse_args(arguments)
    root = Path.cwd()
    try:
        config: AppConfig = load_config(args.config or default_config_path(root))
        if args.sentence_citations:
            config = config.model_copy(update={"sentence_citations": True})
        if args.lean_sources:
            config = config.model_copy(update={"lean_sources": True})
        if args.span_checker:
            config = config.model_copy(update={"span_checker": True})
        if args.lean_checker:
            config = config.model_copy(update={"lean_checker": True})
        ingestion_records = []
        if args.sources is not None:
            source_data = json.loads(args.sources.read_text(encoding="utf-8-sig"))   # Windows editors add a BOM
            sources = TypeAdapter(list[Source]).validate_python(source_data)
        elif args.text is not None:
            ingested = ingest_pasted_text(args.text)
            sources = [ingested.source]
            ingestion_records = [ingested.record]
        else:
            ingested = StaticUrlFetcher().fetch(args.url)
            sources = [ingested.source]
            ingestion_records = [ingested.record]
        if args.preview_evidence:
            if args.promote_memory:
                raise ValueError("evidence preview cannot promote memory")
            print(compile_evidence(args.question, sources, config.retrieval).serialized())
            return 0
        researcher, verifier = _adapter(config.researcher), _adapter(config.verifier)
        if args.require_identity or any(
                getattr(config, role).model_sha256 for role in ("researcher", "verifier")):
            report = verify_identity(config, strict=args.require_identity)   # hashes once per launch
            if not report.ok:
                raise ValueError("model identity check failed: " + "; ".join(report.failures()))
            attach_identity(researcher, report.roles["researcher"])
            attach_identity(verifier, report.roles["verifier"])
        orchestrator = Orchestrator(root, config, researcher, verifier)
        result = orchestrator.run(
            args.question, sources, project=args.project, queue_findings=args.promote_memory,
            focused_evidence=args.focused_evidence,
        )
        if ingestion_records:
            write_ingestion_sidecar(
                (root / config.paths.runs / result.run_id).resolve(), ingestion_records
            )
        print(f"{result.status}: {result.run_id}")
        if result.escalation.requested:
            print("Escalation metadata: " + ", ".join(
                reason.value for reason in result.escalation.reasons
            ))
        return 0
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


def _memory_main(argv: list[str]) -> int:
    args = build_memory_parser().parse_args(argv)
    root = Path.cwd().resolve()
    try:
        database = ((root / args.database).resolve() if args.database is not None
                    else database_path(root, args.config or default_config_path(root)))
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    if not database.is_relative_to(root):
        print("ERROR: database path must stay within repository root", file=sys.stderr)
        return 1
    try:
        store = MemoryStore(database, ORCHESTRATOR_CAPABILITIES, initialize=False)
    except (OSError, sqlite3.Error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    try:
        if args.memory_command == "show":
            record = store.get_knowledge_record(args.stable_id)
            if record is None:
                print(f"ERROR: knowledge record not found: {args.stable_id}", file=sys.stderr)
                return 1
            result = record.model_dump(mode="json")
            result["relationships"] = [
                item.model_dump(mode="json") for item in store.relationships_for(args.stable_id)
            ]
            result["residuals"] = [
                item.model_dump(mode="json") for item in store.residuals_for(args.stable_id)
            ]
        elif args.memory_command == "search":
            result = [
                item.model_dump(mode="json") for item in store.search_knowledge(
                    args.query, record_type=args.type,
                    verification_state=args.state, limit=args.limit,
                )
            ]
        else:
            record = store.get_knowledge_record(args.stable_id)
            if record is None:
                print(f"ERROR: knowledge record not found: {args.stable_id}", file=sys.stderr)
                return 1
            if args.memory_command == "deps":
                result = {
                    "stable_id": args.stable_id,
                    "dependencies": [
                        item.model_dump(mode="json")
                        for item in store.dependencies_for(args.stable_id)
                    ],
                    "dependents": [
                        item.model_dump(mode="json")
                        for item in store.dependents_for(args.stable_id)
                    ],
                }
            else:
                result = {
                    "stable_id": args.stable_id,
                    "contradictions": [
                        item.model_dump(mode="json")
                        for item in store.contradictions_for(args.stable_id)
                    ],
                }
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
        return 0
    except (sqlite3.Error, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
