"""Deterministic, bounded source excerpts; selection is never verification."""
from __future__ import annotations

import hashlib
import heapq
import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .models import Provenance, ResearchOutput, Source


class RetrievalLimits(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    max_packet_characters: int = Field(default=12000, ge=1000, le=48000, strict=True)
    max_passages: int = Field(default=16, ge=1, le=64, strict=True)
    max_passage_characters: int = Field(default=1200, ge=128, le=4000, strict=True)
    max_candidates: int = Field(default=128, ge=1, le=512, strict=True)
    max_source_characters: int = Field(default=2000000, ge=1, le=16000000, strict=True)
    max_search_terms: int = Field(default=12, ge=1, le=32, strict=True)


class PacketModel(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)


class TextRange(PacketModel):
    start: int = Field(ge=0, strict=True)
    end: int = Field(gt=0, strict=True)


class Passage(TextRange):
    source_id: str
    text: str = Field(min_length=1)
    matched_terms: list[str]


class PacketSource(PacketModel):
    source_id: str
    title: str
    content_hash: str
    provenance: Provenance
    total_characters: int
    omitted_characters: int
    omitted_ranges: list[TextRange]


class EvidencePacket(PacketModel):
    method: Literal['lexical-chunks-v1'] = 'lexical-chunks-v1'
    offset_unit: Literal['unicode_code_points'] = 'unicode_code_points'
    limits: RetrievalLimits
    question: str
    search_terms: list[str]
    sources: list[PacketSource]
    passages: list[Passage]
    limitation: str = ('Selected passages are incomplete evidence. Omitted text may contain '
                       'contradictions or qualifications. No lexical match is not evidence of absence.')

    def serialized(self) -> str:
        return json.dumps(self.model_dump(mode='json', exclude_none=True), ensure_ascii=False, separators=(',', ':'))

    def validate_sources(self, sources: list[Source]) -> None:
        originals = {s.source_id: s for s in sources}
        if len(originals) != len(sources) or len(self.sources) != len(originals):
            raise ValueError('packet source identity mismatch')
        if {s.source_id for s in self.sources} != set(originals):
            raise ValueError('packet source identity mismatch')
        if any(p.source_id not in originals for p in self.passages):
            raise ValueError('passage references an unknown source')
        for item in self.sources:
            source = originals[item.source_id]
            digest = _digest(source.content)
            expected_provenance = source.provenance.model_copy(update={'content_hash': digest})
            if (item.content_hash != digest or item.provenance != expected_provenance or
                    item.title != source.title or item.total_characters != len(source.content)):
                raise ValueError('packet source version or provenance mismatch')
            selected = sorted((p for p in self.passages if p.source_id == item.source_id), key=lambda p: p.start)
            previous_end = 0
            for passage in selected:
                if (not previous_end <= passage.start < passage.end <= len(source.content) or
                        source.content[passage.start:passage.end] != passage.text):
                    raise ValueError('passage does not match original source offsets')
                previous_end = passage.end
            omitted = _omitted(len(source.content), selected)
            if item.omitted_ranges != omitted or item.omitted_characters != sum(r.end - r.start for r in omitted):
                raise ValueError('packet omission accounting mismatch')

    def validate_research(self, research: ResearchOutput) -> None:
        for evidence in research.evidence:
            if not any(p.source_id == evidence.source_id and evidence.quotation in p.text for p in self.passages):
                raise ValueError('research quotation is not verbatim in a selected source passage')


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _omitted(length: int, passages: list[Passage]) -> list[TextRange]:
    cursor = 0
    result = []
    for passage in sorted(passages, key=lambda p: p.start):
        if cursor < passage.start:
            result.append(TextRange(start=cursor, end=passage.start))
        cursor = passage.end
    if cursor < length:
        result.append(TextRange(start=cursor, end=length))
    return result


_STOP = frozenset('the and for that this what which does from with are how why can source sources reported report is of to in on at an as by or be it'.split())


def _chunks(text: str, maximum: int):
    start = 0
    while start < len(text):
        end = min(start + maximum, len(text))
        if end < len(text):
            # Prefer a paragraph boundary, otherwise whitespace in the latter half.
            boundary = text.rfind('\n\n', start + maximum // 2, end)
            if boundary >= 0:
                end = boundary + 2
            else:
                boundaries = list(re.finditer(r'\s', text[start + maximum // 2:end]))
                if boundaries:
                    end = start + maximum // 2 + boundaries[-1].end()
        yield start, end
        start = end


def compile_evidence(question: str, sources: list[Source], limits: RetrievalLimits | None = None) -> EvidencePacket:
    limits = limits or RetrievalLimits()
    limits = RetrievalLimits.model_validate(limits.model_dump())
    if not question.strip() or len(question) > limits.max_packet_characters:
        raise ValueError('retrieval question must be nonempty and fit the packet budget')
    if not sources or len(sources) > 8 or len({s.source_id for s in sources}) != len(sources):
        raise ValueError('retrieval requires 1..8 sources with unique IDs')
    if sum(len(s.content) for s in sources) > limits.max_source_characters:
        raise ValueError('retrieval source character limit exceeded')
    query_terms = set()
    for match in re.finditer(r'\w+', question):
        word = match.group()
        acronym = word.isupper() and 2 <= len(word) <= 6
        if (len(word) >= 2 or word.isdigit()) and (acronym or word.casefold() not in _STOP):
            query_terms.add(word if acronym else word.casefold())
    terms = sorted(query_terms, key=lambda t: (-len(t), t))[:limits.max_search_terms]
    patterns = [(term, re.compile(r'(?<!\w)' + re.escape(term) + r'(?!\w)',
                                 0 if term.isupper() else re.IGNORECASE)) for term in terms]
    descriptors = []
    for source in sources:
        digest = _digest(source.content)
        descriptors.append(PacketSource(source_id=source.source_id, title=source.title, content_hash=digest,
            provenance=source.provenance.model_copy(update={'content_hash': digest}), total_characters=len(source.content),
            omitted_characters=len(source.content), omitted_ranges=[TextRange(start=0, end=len(source.content))]))
    packet = EvidencePacket(question=question, search_terms=terms, sources=descriptors, passages=[], limits=limits)
    if len(packet.serialized()) > limits.max_packet_characters:
        raise ValueError('source metadata and omission accounting exceed packet budget')

    def candidates():
        for index, source in enumerate(sources):
            for start, end in _chunks(source.content, limits.max_passage_characters):
                text = source.content[start:end]
                matches = [term for term, pattern in patterns if pattern.search(text)]
                if matches:
                    yield (-len(matches), index, start, end, matches)

    # Bounded retained pool even for long sources; ties are source order then offset.
    ranked = heapq.nsmallest(limits.max_candidates, candidates(), key=lambda c: c[:3])
    for _, index, start, end, matches in ranked:
        if len(packet.passages) >= limits.max_passages:
            break
        source = sources[index]
        passage = Passage(source_id=source.source_id, start=start, end=end,
                          text=source.content[start:end], matched_terms=matches)
        selected = sorted([*packet.passages, passage], key=lambda p: (next(i for i, s in enumerate(sources) if s.source_id == p.source_id), p.start))
        updated = []
        for descriptor in descriptors:
            omissions = _omitted(descriptor.total_characters, [p for p in selected if p.source_id == descriptor.source_id])
            updated.append(descriptor.model_copy(update={'omitted_ranges': omissions,
                'omitted_characters': sum(r.end - r.start for r in omissions)}))
        candidate = packet.model_copy(update={'passages': selected, 'sources': updated})
        if len(candidate.serialized()) <= limits.max_packet_characters:
            packet = candidate
    packet.validate_sources(sources)
    return packet
