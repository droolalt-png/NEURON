from __future__ import annotations

from typing import TYPE_CHECKING

from pathlib import Path
from dataclasses import dataclass, replace
from datetime import datetime
import json
import time
from time import perf_counter
from uuid import uuid4

from .adapters import AdapterError, ModelAdapter
from .adapters.base import GenerationUsage, usage_gaps
from .capabilities import ORCHESTRATOR_CAPABILITIES
from .config import AppConfig
from .context import ContextBudgetExceeded, research_context, verifier_context
from .ollama_runtime import estimate_tokens
from .models import normalize_escalations
from .models import (
    AuditOutput, AuditResult, AuditStatus, EscalationReason, EscalationRequest, MemoryRecord,
    MemoryType, ProvisionalFinding, ResearchOutput, ResearchRun, ResearchTask,
    Source, utc_now,
)
from .finding_quality import (BACKGROUND_RATIONALE, ENTITY_RATIONALE, GOAL_RATIONALE,
                              background_quotes, goal_statement, unseen_entities)
from .harness import describe as describe_harness
from .priors_schema import ResearchOutputWithPriors
from .pending import PendingQueue
from .quote_check import check_quotes, precheck_quotes, near_quote_claims
from .storage.cache import SourceCache
from .storage.memory import MemoryStore
from .storage.runs import RunStore
from .retrieval import compile_evidence
from . import sentence_pipeline, untrusted
from .prompt_rules import RESULT_RULE  # noqa: F401  (re-exported for tests)

if TYPE_CHECKING:   # memory_context loads recall and semantic search; only the loop needs it
    from .memory_context import MemoryContext


# Verifier failures worth one more try: malformed JSON, or a generation that ended unfinished.
RETRYABLE_VERIFIER_ERRORS = ("model returned invalid structured output", "Ollama returned an incomplete response")


@dataclass
class ResearchedRun:
    """A run between its researcher and verifier calls (Orchestrator.research -> verify)."""
    run_id: str
    task: ResearchTask
    store: RunStore
    sources: list[Source]
    research: ResearchOutput
    started_at: datetime
    queue: bool


# Indentation and line breaks are output tokens the model spends time writing; the answer is
# the same JSON either way. Opt-in (config compact_replies) until a PC run shows the saving.
COMPACT_REPLY_RULE = "Write the JSON on a single line, with no indentation or line breaks."


class Orchestrator:
    sleep = time.sleep

    def __init__(self, root: Path, config: AppConfig, researcher: ModelAdapter,
                 verifier: ModelAdapter, *, memory_context: MemoryContext | None = None):
        self.root = root.resolve()
        self.memory_context = memory_context   # prior findings for the researcher only
        self.config = config
        self.researcher = researcher
        self.verifier = verifier
        self.runs_path = _resolve_inside(self.root, config.paths.runs, "runs")
        self.cache_path = _resolve_inside(self.root, config.paths.cache, "cache")
        self.database_path = _resolve_inside(self.root, config.paths.database, "database")
        self.pending_path = self.database_path.with_name("pending.db")
        # call_id of the latest MODEL_REQUEST per role, repeated on its USAGE and RESPONSE.
        self._call_ids: dict[str, str] = {}

    def run(self, question: str, sources: list[Source], *, project: str = "default",
            promote_memory: bool = False, focused_evidence: bool = False,
            queue_findings: bool = False) -> ResearchRun:
        return self.verify(self.research(question, sources, project=project, promote_memory=promote_memory,
                                         focused_evidence=focused_evidence, queue_findings=queue_findings))

    def research(self, question: str, sources: list[Source], *, project: str = "default",
                 promote_memory: bool = False, focused_evidence: bool = False,
                 queue_findings: bool = False) -> ResearchedRun:
        """The researcher half of run(). verify() finishes it; the loop may research several
        papers before verifying them, so the GPU swaps models once per batch, not per paper."""
        if promote_memory and queue_findings:
            raise ValueError("choose promote_memory or queue_findings, not both")
        if self.config.sentence_citations and focused_evidence:
            raise ValueError("sentence citations cannot be combined with focused evidence")
        if not sources:
            raise ValueError("at least one structured source is required")
        if len(sources) > self.config.limits.max_sources:
            raise ValueError("source count exceeds configured maximum")
        if len({source.source_id for source in sources}) != len(sources):
            raise ValueError("source IDs must be unique")

        run_id = f"RUN-{utc_now():%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
        task = ResearchTask(task_id=f"TASK-{uuid4().hex[:8]}", question=question, project=project)
        store = RunStore(self.runs_path, run_id, ORCHESTRATOR_CAPABILITIES)
        store.events.emit("RUN_STARTED", run_id=run_id, task_id=task.task_id)
        store.write_json("task.json", task)
        started_at = utc_now()

        try:
            normalized = self._cache_sources(sources, store)
            store.write_json("sources.json", [item.model_dump(mode="json") for item in normalized])
            indexes, sentence_sources = None, None
            if self.config.sentence_citations:
                indexes = sentence_pipeline.indexes_for(normalized)
                sentence_sources = sentence_pipeline.index_records(normalized, indexes)
                store.write_json("sentence_index.json", sentence_sources)
            packet = None
            if focused_evidence:
                packet = compile_evidence(task.question, normalized, self.config.retrieval)
                store.write_json("evidence_packet.json", packet)
                if not packet.passages:
                    raise ValueError("no matching passages fit the retrieval packet; refine the question or use full-source mode")
                # Never spend research tokens when even source-only verifier input cannot fit.
                self._context_sizes(
                    self._prompt("verifier"),
                    verifier_context(task, normalized, ResearchOutput(evidence=[], claims=[]),
                                     self.config.limits.context_character_budget,
                                     lean=self.config.lean_sources, checker=self.config.lean_checker),
                    AuditOutput,
                    "verifier",
                )

            store.events.emit("TASK_STARTED", role="researcher")
            researcher_prompt = self._prompt("researcher")
            if indexes is not None:
                researcher_prompt = sentence_pipeline.researcher_prompt(researcher_prompt)
            harness = describe_harness(
                self.config, researcher_prompt, self._prompt("verifier"),
                memory_context=(self.memory_context.harness_settings() if self.memory_context else False),
                focused_evidence=focused_evidence)
            store.write_json("harness.json", harness)
            store.events.emit("HARNESS", harness_id=harness["harness_id"])
            research_input, research_model, supplied = self._research_input(
                store, task, normalized, packet, researcher_prompt, sentence_sources)
            research = self._generate(store, "researcher", self.researcher, researcher_prompt,
                                      research_input, research_model)
            if indexes is not None:
                store.write_json("sentence_research.json", research)
                research = sentence_pipeline.resolve_research(research, indexes)
            if isinstance(research, ResearchOutputWithPriors):
                research = self._split_relations(store, research, supplied)
            research.validate_links(normalized)
            if packet is not None:
                packet.validate_research(research)
            store.events.emit("MODEL_RESPONSE", role="researcher", call_id=self._call_ids.get("researcher"))
            for claim in research.claims:
                store.events.emit("CLAIM_CREATED", claim_id=claim.claim_id)
            store.write_json("evidence.json", research.evidence)
            store.write_json("claims.json", research.claims)
        except Exception as error:
            self._failed(store, run_id, task, started_at, error)
            raise
        return ResearchedRun(run_id, task, store, normalized, research, started_at,
                             promote_memory or queue_findings)

    def verify(self, researched: ResearchedRun) -> ResearchRun:
        """The verifier half of run(): audit, quote check, queue PASS findings, write the result."""
        run_id, task, store = researched.run_id, researched.task, researched.store
        normalized, research, started_at = researched.sources, researched.research, researched.started_at
        try:
            # A goal with no number ("The paper investigates ...") fails without a model call.
            goals = [claim for claim in research.claims if goal_statement(claim.statement)]
            for claim in goals:
                store.events.emit("CLAIM_FAILED_UNCHECKED", claim_id=claim.claim_id, reason="goal, not a result")
            goal_ids = {claim.claim_id for claim in goals}
            backgrounds = {}
            if self.config.result_gate:
                evidence = {item.evidence_id: item.quotation for item in research.evidence}
                for claim in research.claims:
                    if claim.claim_id in goal_ids:
                        continue
                    quotations = [evidence[eid] for eid in claim.evidence_ids if eid in evidence]
                    kind = background_quotes(quotations) if len(quotations) == len(claim.evidence_ids) else None
                    if kind:
                        backgrounds[claim.claim_id] = kind
                        store.events.emit("CLAIM_FAILED_UNCHECKED", claim_id=claim.claim_id,
                                          reason="background, not a result")
            entities = {}
            if self.config.entity_gate:
                content = {source.source_id: source.content for source in researched.sources}
                for claim in research.claims:
                    if claim.claim_id in goal_ids or claim.claim_id in backgrounds:
                        continue
                    names = unseen_entities(claim.statement, [content[source_id] for source_id in claim.source_ids
                                                              if source_id in content])
                    if names:
                        entities[claim.claim_id] = names
                        store.events.emit("CLAIM_FAILED_UNCHECKED", claim_id=claim.claim_id,
                                          reason="entity not in source")
            injected: dict[str, tuple[str, list[str]]] = {}
            reports: dict[str, untrusted.Report] = {}
            if self.config.injection_gate:
                # The title reaches both models too, and a fetched page sets its own title.
                reports = {source.source_id: untrusted.scan(source.title + "\n" + source.content)
                           for source in researched.sources}
                for source_id, report in reports.items():
                    if report.signals:
                        store.events.emit("SOURCE_AIMED_AT_AI", source_id=source_id, strong=len(report.strong),
                                          weak=len(report.weak), labels=sorted({s.label for s in report.signals}))
                quotations = {item.evidence_id: item.quotation for item in research.evidence}
                for claim in research.claims:
                    if claim.claim_id in goal_ids or claim.claim_id in backgrounds or claim.claim_id in entities:
                        continue
                    found = ("claim", untrusted.aimed_at_ai(claim.statement))
                    for evidence_id in claim.evidence_ids:
                        if found[1]:
                            break
                        found = ("cited quotation", untrusted.aimed_at_ai(quotations.get(evidence_id, "")))
                    if found[1]:
                        injected[claim.claim_id] = found
                        store.events.emit("CLAIM_FAILED_UNCHECKED", claim_id=claim.claim_id,
                                          reason="aimed at an AI")
            if any(report.signals for report in reports.values()):
                store.write_json("untrusted.json", {source_id: report.summary()
                                                    for source_id, report in reports.items() if report.signals})
            checked = research.model_copy(update={
                "claims": [claim for claim in research.claims
                           if claim.claim_id not in goal_ids and claim.claim_id not in backgrounds
                           and claim.claim_id not in entities and claim.claim_id not in injected]})
            unquoted: list[AuditResult] = []
            if self.config.lean_checker:   # a claim whose quote is missing could only end as FAIL
                checked, unquoted, early = precheck_quotes(checked, normalized)
                for claim_id, evidence_id in early:
                    store.events.emit("QUOTE_CHECK_FAILED", claim_id=claim_id, evidence_id=evidence_id)
            near = near_quote_claims(checked, normalized) if self.config.near_quote_pass else set()
            checked = checked.model_copy(update={"claims": [c for c in checked.claims if c.claim_id not in near]})
            if checked.claims:
                store.events.emit("TASK_STARTED", role="verifier")
                audit = self._generate_verifier(store,
                    self._prompt("verifier"),
                    verifier_context(task, normalized, checked, self.config.limits.context_character_budget,
                                     span=self.config.span_checker, lean=self.config.lean_sources,
                                     checker=self.config.lean_checker, **self._fence(normalized)),
                    AuditOutput,
                )
            else:   # nothing to check: re-reading the whole paper would only spend GPU time
                audit = AuditOutput(results=[])
                store.events.emit("VERIFIER_SKIPPED", reason=_skip_reason(research, goals, unquoted, backgrounds or entities or injected))
            audit.validate_links(checked)
            order = {claim.claim_id: index for index, claim in enumerate(research.claims)}
            audit = AuditOutput(results=sorted(audit.results + unquoted + [
                AuditResult(claim_id=claim_id, status=AuditStatus.PASS, rationale="near-verbatim quote")
                for claim_id in near] + [
                AuditResult(claim_id=claim.claim_id, status=AuditStatus.FAIL, rationale=GOAL_RATIONALE)
                for claim in goals] + [
                AuditResult(claim_id=claim_id, status=AuditStatus.FAIL,
                            rationale=BACKGROUND_RATIONALE.format(kind=kind))
                for claim_id, kind in backgrounds.items()] + [
                AuditResult(claim_id=claim_id, status=AuditStatus.FAIL,
                            rationale=ENTITY_RATIONALE.format(names=", ".join(names)))
                for claim_id, names in entities.items()] + [
                AuditResult(claim_id=claim_id, status=AuditStatus.FAIL,
                            rationale=untrusted.CLAIM_RATIONALE.format(what=what, labels=", ".join(labels)))
                for claim_id, (what, labels) in injected.items()], key=lambda result: order[result.claim_id]))
            audit.validate_links(research)
            audit = self._normalize_escalations(research, audit)
            audit, misses = check_quotes(research, normalized, audit, latex=self.config.lean_checker,
                                         hedges=self.config.lean_checker)
            for claim_id, evidence_id in misses:
                store.events.emit("QUOTE_CHECK_FAILED", claim_id=claim_id, evidence_id=evidence_id)
            held = {source_id: sorted({s.label for s in report.strong}) for source_id, report in reports.items()
                    if report.strong}
            if held:   # a hidden channel or an order to this pipeline: nothing from that paper may PASS
                sources_of = {claim.claim_id: claim.source_ids for claim in research.claims}
                results = []
                for result in audit.results:
                    labels = sorted({label for source_id in sources_of.get(result.claim_id, ())
                                     for label in held.get(source_id, ())})
                    if result.status is AuditStatus.PASS and labels:
                        store.events.emit("CLAIM_HELD_BACK", claim_id=result.claim_id, reason="source aimed at an AI")
                        result = result.model_copy(update={
                            "status": AuditStatus.UNCERTAIN,
                            "rationale": untrusted.SOURCE_RATIONALE.format(labels=", ".join(labels),
                                                                          rationale=result.rationale)})
                    results.append(result)
                # Held findings follow the uncertainty policy: VERIFIER_UNCERTAIN, so the escalation names them.
                audit = self._normalize_escalations(research, AuditOutput(results=results))
            if checked.claims:
                store.events.emit("MODEL_RESPONSE", role="verifier", call_id=self._call_ids.get("verifier"))
            for result in audit.results:
                store.events.emit("CLAIM_VERIFIED", claim_id=result.claim_id, status=result.status.value)
            store.write_json("audit.json", audit)

            escalation = _aggregate_escalation(research, audit, self.config.limits.max_research_rounds)
            if escalation.requested:
                store.events.emit(
                    "ESCALATION_REQUESTED",
                    reasons=[reason.value for reason in escalation.reasons],
                    claim_ids=escalation.claim_ids,
                )
            if researched.queue:
                self._promote_passed(task, run_id, normalized, research, audit, store,
                                     queue=True)

            run = ResearchRun(
                run_id=run_id, task=task, status="COMPLETED", started_at=started_at,
                completed_at=utc_now(), escalation=escalation,
            )
            store.write_text("final.md", _render_final(task, research, audit, escalation))
            store.write_json("run.json", run)
            store.events.emit("RUN_COMPLETED", run_id=run_id)
            return run
        except Exception as error:
            self._failed(store, run_id, task, started_at, error)
            raise

    def _failed(self, store: RunStore, run_id: str, task: ResearchTask, started_at, error: Exception) -> None:
        try:   # the caller links its failed read to this run folder (run.json says FAILED)
            error.run_id = run_id
        except AttributeError:
            pass
        store.events.emit("ERROR", error_type=type(error).__name__)
        escalation = EscalationRequest(
            requested=True, reasons=[EscalationReason.TOOL_FAILURE], detail=str(error)
        )
        run = ResearchRun(
            run_id=run_id, task=task, status="FAILED", started_at=started_at,
            completed_at=utc_now(), escalation=escalation, error=str(error),
        )
        store.write_json("run.json", run)

    def _research_input(self, store: RunStore, task: ResearchTask, sources: list[Source],
                        packet, system: str, sentence_sources=None) -> tuple[str, type, set[str]]:
        """Researcher context, with owner-approved prior findings when memory context is on.

        Prior findings never reach the verifier. When none are selected (or the feature is
        off) the context and schema are exactly those of a plain run.
        """
        budget = self.config.limits.context_character_budget
        model = sentence_pipeline.SentenceResearch if sentence_sources is not None else ResearchOutput
        priors_model = (sentence_pipeline.SentenceResearchWithPriors if sentence_sources is not None
                        else ResearchOutputWithPriors)
        lean = self.config.lean_sources
        fenced = self._fence(sources)
        plain = research_context(task, sources, budget, packet, sentence_sources=sentence_sources, lean=lean,
                                 **fenced)
        if self.memory_context is None or not self.memory_context.settings.enabled:
            return plain, model, set()
        selection = self.memory_context.select(self.database_path, self.pending_path, sources, self.runs_path)
        # Drop the lowest-ranked prior findings until the whole request fits the budget.
        lowest = 0 if selection.pooled else 1   # pooled answers alone are still worth sending
        for count in range(len(selection.records), lowest - 1, -1):
            candidate = selection.limited(count)
            try:
                text = research_context(task, sources, budget, packet, memory=candidate.render(),
                                        sentence_sources=sentence_sources, lean=lean, **fenced)
                self._context_sizes(system, text, priors_model, "researcher")
            except ContextBudgetExceeded:
                continue
            selection = candidate
            break
        else:
            selection, text = replace(selection.limited(0), pooled=()), plain
        store.write_json("memory_context.json", selection.artifact(self.memory_context.settings))
        store.events.emit("MEMORY_CONTEXT", role="researcher", memory_ids=selection.memory_ids,
                          mode=selection.mode, eligible=selection.eligible,
                          excluded_same_paper=len(selection.excluded_same_paper),
                          pooled_topics=len(selection.pooled))
        if not selection.records and not selection.pooled:
            return plain, model, set()
        return text, priors_model, set(selection.memory_ids)

    def _fence(self, sources: list[Source]) -> dict:
        """Keyword arguments for the context builders: a fresh nonce per call when untrusted_fence is on."""
        if not self.config.untrusted_fence:
            return {}
        flagged = {source.source_id: report for source in sources
                   if (report := untrusted.scan(source.title + "\n" + source.content)).signals}
        return {"fence_nonce": uuid4().hex[:12], "flagged": flagged}

    def _split_relations(self, store: RunStore, research: ResearchOutputWithPriors,
                         supplied: set[str]) -> ResearchOutput:
        plain, kept, dropped = research.split(supplied)
        store.write_json("memory_relations.json", {"relations": kept, "dropped": dropped})
        for item in kept:
            store.events.emit("MEMORY_RELATION", **item)
        for item in dropped:   # an ID that was not supplied: recorded, never trusted
            store.events.emit("MEMORY_RELATION_DROPPED", **item)
        return plain

    def _generate(self, store: RunStore, role: str, adapter: ModelAdapter,
                  system: str, user: str, response_model):
        input_characters, schema_characters = self._context_sizes(system, user, response_model, role)
        settings = getattr(self.config, role)
        call_id = uuid4().hex
        self._call_ids[role] = call_id
        store.write_json(f"call-{call_id}-request.json", {
            "role": role, "call_id": call_id, "system": system, "user": user,
            "schema": response_model.model_json_schema()})
        store.events.emit("MODEL_REQUEST", provider=settings.provider, role=role, call_id=call_id,
                          model=settings.model, api=_api_mode(adapter))
        started = perf_counter()
        status = "FAILED"
        adapter.last_completion = None
        try:
            output = adapter.generate(system, user, response_model)
            status = "COMPLETED"
            return output
        finally:
            usage = getattr(adapter, "last_usage", None)
            if not isinstance(usage, GenerationUsage):
                usage = GenerationUsage()
            gaps = usage_gaps(usage)
            store.write_json(f"call-{call_id}-completion.json", {
                "role": role, "call_id": call_id, "status": status,
                "completion": getattr(adapter, "last_completion", None)})
            store.events.emit(
                "MODEL_USAGE", role=role, call_id=call_id, provider_call_id=usage.provider_call_id,
                input_characters=input_characters,
                schema_characters=schema_characters, output_characters=usage.output_characters,
                input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                total_tokens=usage.total_tokens, total_tokens_basis=usage.total_tokens_basis,
                max_output_tokens=getattr(adapter, "max_output_tokens", None),
                duration_seconds=round(perf_counter() - started, 6), status=status,
                model_identity=getattr(adapter, "last_identity", None),
                stop_reason=usage.stop_reason, reasoning_characters=usage.reasoning_characters,
                usage_complete=not gaps, usage_gaps=gaps,
            )

    def _prompt(self, name: str) -> str:
        """The system prompt for a role; prompts/compact/ when config.compact_prompts is on."""
        return system_prompt(self.root, self.config, name)

    def _generate_verifier(self, store: RunStore, system: str, user: str, response_model):
        """Retry invalid or incomplete verifier output according to the configured schedule."""
        try:
            return self._generate(store, "verifier", self.verifier, system, user, response_model)
        except AdapterError as error:
            if (self.config.limits.max_verifier_retries == 0 or
                    not str(error).startswith(RETRYABLE_VERIFIER_ERRORS)):
                raise
            backoff = self.config.limits.verifier_retry_backoff
            if not backoff:
                store.events.emit("RETRY", role="verifier", attempt=2)
                return self._generate(store, "verifier", self.verifier, system, user, response_model)
            for attempt, wait in enumerate(backoff, start=2):
                self.sleep(wait)
                store.events.emit("RETRY", role="verifier", attempt=attempt, wait_seconds=wait)
                try:
                    return self._generate(store, "verifier", self.verifier, system, user, response_model)
                except AdapterError as retry_error:
                    if not str(retry_error).startswith(RETRYABLE_VERIFIER_ERRORS) or attempt == len(backoff) + 1:
                        raise

    def _context_sizes(self, system: str, user: str, response_model,
                       role: str | None = None) -> tuple[int, int]:
        schema_characters = len(json.dumps(response_model.model_json_schema(),
                                          ensure_ascii=False, separators=(",", ":")))
        input_characters = len(system) + len(user)
        if input_characters + schema_characters > self.config.limits.context_character_budget:
            raise ContextBudgetExceeded("system, context and output schema exceed context character budget")
        settings = getattr(self.config, role, None) if role else None
        if settings is not None and settings.context_tokens:
            # The model's own window, not just characters: a prompt that does not fit is cut by
            # Ollama without any error, so it is refused (or trimmed by the caller) here.
            schema = json.dumps(response_model.model_json_schema(), ensure_ascii=False, separators=(",", ":"))
            needed = estimate_tokens(system, user, schema) + settings.max_output_tokens
            if needed > settings.context_tokens:
                raise ContextBudgetExceeded(
                    f"{role} request needs about {needed:,} tokens; {settings.model} is set to "
                    f"context_tokens = {settings.context_tokens:,}")
        return input_characters, schema_characters

    def _cache_sources(self, sources: list[Source], store: RunStore) -> list[Source]:
        cache = SourceCache(self.cache_path, ORCHESTRATOR_CAPABILITIES)
        normalized = []
        for source in sources:
            digest, hit = cache.put(source.content, source.provenance.model_dump(mode="json"))
            provenance = source.provenance.model_copy(update={"content_hash": digest})
            item = source.model_copy(update={"provenance": provenance, "cache_hit": hit})
            normalized.append(item)
            store.events.emit("CACHE_HIT" if hit else "SOURCE_FETCH",
                              source_id=item.source_id, content_hash=digest)
        return normalized

    def _normalize_escalations(self, research: ResearchOutput, audit: AuditOutput) -> AuditOutput:
        return normalize_escalations(research, audit)

    def _promote_passed(self, task: ResearchTask, run_id: str, sources: list[Source],
                        research: ResearchOutput, audit: AuditOutput, store: RunStore, *,
                        queue: bool = False) -> None:
        memory = PendingQueue(self.pending_path)
        source_by_id = {source.source_id: source for source in sources}
        audit_by_id = {item.claim_id: item for item in audit.results}
        try:
            for claim in research.claims:
                result = audit_by_id[claim.claim_id]
                finding = ProvisionalFinding(claim=claim, audit=result)
                # An escalated PASS (ESCALATION_REQUESTED names it) can never pass acceptance.inspect_run,
                # so queueing it would only show the owner a finding that review always refuses.
                if not finding.eligible_for_memory or result.escalation_reasons:
                    continue
                provenance = {
                    source_id: source_by_id[source_id].provenance.model_dump(mode="json")
                    for source_id in claim.source_ids
                }
                record = MemoryRecord(
                    id=f"MEM-{uuid4().hex}", type=MemoryType.FINDING,
                    statement=claim.statement, why=result.rationale, project=task.project,
                    source_run_id=run_id, source_claim_id=claim.claim_id,
                    provenance=provenance, confidence=claim.confidence, importance=0.5,
                )
                memory.add(finding, record, researcher_model=self.config.researcher.model,
                           verifier_model=self.config.verifier.model)
                store.events.emit("FINDING_QUEUED", claim_id=claim.claim_id, memory_id=record.id)
        finally:
            memory.close()


def _skip_reason(research: ResearchOutput, goals: list, unquoted: list[AuditResult], backgrounds: dict | None = None) -> str:
    if not research.claims:
        return "no claims"
    if backgrounds:
        return "only claims resolved before verification"
    if goals and unquoted:
        return "only goal statements and quotes not in the source"
    return "only quotes not in the source" if unquoted else "only goal statements"


def _api_mode(adapter) -> str | None:
    api = getattr(adapter, "api", None)
    return api if isinstance(api, str) else None


def _read_prompt(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def system_prompt(root: Path, config: AppConfig, name: str) -> str:
    """The system prompt a run sends for a role ("researcher" or "verifier"), switches applied.

    Shared with train_eval, so an eval scores the same prompts a run would send."""
    folder = root / "prompts" / ("compact" if config.compact_prompts else "")
    prompt = _read_prompt(folder / f"{name}.md")
    if name == "verifier" and config.result_rule_prompt:
        prompt = prompt.rstrip("\n") + "\n\n" + RESULT_RULE
    return prompt.rstrip("\n") + "\n\n" + COMPACT_REPLY_RULE if config.compact_replies else prompt


def _resolve_inside(root: Path, configured: str, label: str) -> Path:
    candidate = (root / configured).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"configured {label} path must stay within repository root")
    return candidate


def _aggregate_escalation(research: ResearchOutput, audit: AuditOutput,
                          max_research_rounds: int) -> EscalationRequest:
    reasons: list[EscalationReason] = []
    claim_ids: list[str] = []
    for result in audit.results:
        if result.escalation_reasons:
            claim_ids.append(result.claim_id)
        for reason in result.escalation_reasons:
            if reason not in reasons:
                reasons.append(reason)
    if any(item.status is AuditStatus.UNCERTAIN for item in audit.results) and max_research_rounds <= 1:
        if EscalationReason.BUDGET_EXHAUSTED not in reasons:
            reasons.append(EscalationReason.BUDGET_EXHAUSTED)
    return EscalationRequest(requested=bool(reasons), reasons=reasons,
                             claim_ids=list(dict.fromkeys(claim_ids)))


def _render_final(task: ResearchTask, research: ResearchOutput, audit: AuditOutput,
                  escalation: EscalationRequest) -> str:
    audits = {item.claim_id: item for item in audit.results}
    lines = [f"# Research Run\n", f"**Question:** {task.question}\n", "## Claims\n"]
    for claim in research.claims:
        result = audits[claim.claim_id]
        lines.append(f"- **{claim.claim_id} — {result.status.value}:** {claim.statement}\n  {result.rationale}")
    if escalation.requested:
        lines.extend(["\n## Escalation metadata\n",
                      ", ".join(reason.value for reason in escalation.reasons)])
    return "\n".join(lines) + "\n"
