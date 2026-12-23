"""Researcher output schema with prior-finding relations.

Kept apart from memory_context so the orchestrator can use the schema without loading
recall, semantic search or the paper feeds.
"""
from __future__ import annotations

from typing import Literal

from pydantic import Field

from .models import Claim, ResearchOutput, StrictModel


class PriorRelation(StrictModel):
    memory_id: str
    relation: Literal["repeats", "extends", "conflicts"]


class ClaimWithPriors(Claim):
    prior_relations: list[PriorRelation] = Field(default_factory=list)


class ResearchOutputWithPriors(ResearchOutput):
    """The researcher's schema when prior findings are supplied; plain otherwise."""
    claims: list[ClaimWithPriors]

    def split(self, supplied: set[str]) -> tuple[ResearchOutput, list[dict], list[dict]]:
        """Plain research output for the rest of the pipeline, plus kept and dropped relations."""
        plain = ResearchOutput(evidence=self.evidence, claims=[
            Claim.model_validate(claim.model_dump(exclude={"prior_relations"})) for claim in self.claims])
        kept, dropped = [], []
        for claim in self.claims:
            for relation in claim.prior_relations:
                item = {"claim_id": claim.claim_id, **relation.model_dump()}
                (kept if relation.memory_id in supplied else dropped).append(item)
        return plain, kept, dropped
