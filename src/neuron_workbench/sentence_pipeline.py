"""Resolve model-selected sentence IDs into the existing evidence contract."""
from dataclasses import asdict
from pydantic import Field

from .priors_schema import ClaimWithPriors, ResearchOutputWithPriors
from .models import Claim, Evidence, ResearchOutput, Source, StrictModel
from .sentence_evidence import METHOD, SentenceIndex


class SentenceEvidence(StrictModel):
    evidence_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    sentence_ids: list[str] = Field(min_length=1)


class SentenceResearch(StrictModel):
    evidence: list[SentenceEvidence]
    claims: list[Claim]


class SentenceResearchWithPriors(SentenceResearch):
    claims: list[ClaimWithPriors]


def indexes_for(sources: list[Source]) -> dict[str, SentenceIndex]:
    if len({s.source_id for s in sources}) != len(sources):
        raise ValueError("source IDs must be unique")
    return {s.source_id: SentenceIndex(s.source_id, s.content) for s in sources}


def index_records(sources: list[Source], indexes: dict[str, SentenceIndex]) -> list[dict]:
    return [{"source_id": s.source_id, "title": s.title,
             "provenance": s.provenance.model_dump(mode="json", exclude_none=True),
             "content_hash": indexes[s.source_id].content_hash, "method": METHOD,
             "offset_unit": "unicode_code_points",
             "sentences": [asdict(span) for span in indexes[s.source_id].sentences]}
            for s in sources]


def resolve_research(research: SentenceResearch, indexes: dict[str, SentenceIndex]) -> ResearchOutput:
    evidence = []
    for item in research.evidence:
        if item.source_id not in indexes:
            raise ValueError(f"unknown citation source: {item.source_id}")
        index = indexes[item.source_id]
        spans = index.resolve(index.cite(tuple(item.sentence_ids)))
        # One Evidence record is one verbatim quotation. Do not bridge omitted spans.
        positions = {span.sentence_id: n for n, span in enumerate(index.sentences)}
        selected = [positions[span.sentence_id] for span in spans]
        if selected != list(range(selected[0], selected[-1] + 1)):
            raise ValueError("one evidence record requires consecutive sentence IDs")
        evidence.append(Evidence(evidence_id=item.evidence_id, source_id=item.source_id,
                                 quotation=index.content[spans[0].start:spans[-1].end]))
    model = ResearchOutputWithPriors if isinstance(research, SentenceResearchWithPriors) else ResearchOutput
    return model(evidence=evidence, claims=research.claims)


def researcher_prompt(system: str) -> str:
    system = system.replace(
        "every evidence record must be a verbatim quotation\nof at least three consecutive words from its source.",
        "every evidence record must select consecutive sentence_ids from its source.").replace(
        "each quotation is verbatim, 3+ consecutive words from its source.",   # prompts/compact/
        "each evidence record selects consecutive sentence_ids from its source.")
    return system + ("\nSentence citation mode: evidence records contain evidence_id, source_id and "
                     "sentence_ids, not generated quotation text. Select only supplied consecutive IDs "
                     "in source order; use enough adjacent sentences to preserve qualifications. "
                     "The resolved quote must contain at least three consecutive words. "
                     "IDs locate text; they do not prove that text supports the claim.\n")
