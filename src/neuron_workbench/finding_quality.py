"""Flag findings that read like a paper's pitch rather than a reported result.

Plain pattern matching, no model. A flag is advice for the owner's review and for the
memory audit. Only one case is decided here without a model: a GOAL_NOT_RESULT finding with
no number in it fails before the verifier sees it (see goal_statement), because the verifier
is told to fail those anyway and the call would only spend GPU time. Everything else is advice:
a real result can use these words, and a vague finding can avoid them. Flags:

* SELF_PROMOTION - novelty or superiority language ("novel", "state of the art",
  "outperforms existing ...") with no number anywhere in the statement.
* GOAL_NOT_RESULT - describes what the work sets out to do ("addresses the challenge",
  "aims to", "we propose", "this paper presents") rather than what it found.
* VAGUE - unfalsifiable breadth ("various", "a wide range of", "many applications") with
  no number.
"""
from __future__ import annotations

import re

_CLAIM_ENTITY = re.compile(r"\b[A-Z][\w.]*(?:-[\w.]+)*")


def claim_entities(statement: str) -> list[str]:
    entities = []
    for match in _CLAIM_ENTITY.finditer(statement):
        entity = match.group().rstrip(".")
        if (any(char.isdigit() for char in entity) or sum(char.isupper() for char in entity) >= 2) and entity not in entities:
            entities.append(entity)
    return entities


def _entity_pattern(entity: str) -> re.Pattern:
    """The name as a whole word, a hyphen or space allowed between any two of its characters and
    a plural or possessive after it: "Llama-3" finds "Llama 3" and "Llama3", "LLM" finds "LLMs"."""
    from .quote_check import normalize

    if len(entity) > 2 and entity[-1] == "s" and (entity[-2].isupper() or entity[-2].isdigit()):
        entity = entity[:-1]   # "LLMs" is the plural of "LLM", "GPT-4s" of "GPT-4"
    chars = [char for char in normalize(entity) if not (char.isspace() or char == "-")]
    return re.compile(r"(?<!\w)" + r"[\s-]?".join(map(re.escape, chars)) + r"(?:'?s|')?(?!\w)")


def unseen_entities(statement: str, texts: list[str]) -> list[str]:
    from .quote_check import normalize

    normalized_texts = [normalize(text) for text in texts]
    return [entity for entity in claim_entities(statement)
            if not any(normalize(entity) in text or _entity_pattern(entity).search(text)   # never stricter
                       for text in normalized_texts)]


ENTITY_RATIONALE = "Failed before checking: {names} does not appear in the source."


_NUMBER = re.compile(r"\d")
# Digits that are not a reported number: names (GPT-4, Qwen2.5, COVID-19, F1), citation markers
# ([12], [3-5]) and years closing a citation ("(Smith et al., 2023)"). Small models copy these in.
# A name has no dot before its digit ("approx.300" is a number); a year needs "(", "," or a name
# before it ("(n = 2016)" and "(up to 2048)" are numbers).
_NAMED_DIGITS = re.compile(r"\b[A-Za-z]\w*?-?\d[\w.]*|\[\d+(?:\s*[,–-]\s*\d+)*\]"
                           r"|(?:[(,]\s*|\b[A-Z][a-z]+\s+)(?:19|20)\d{2}[a-z]?(?=\s*[);\]])")


def _has_number(statement: str) -> bool:
    return bool(_NUMBER.search(_NAMED_DIGITS.sub(" ", statement)))


_PATTERNS = {
    "SELF_PROMOTION": re.compile(
        r"\b(novel|state[- ]of[- ]the[- ]art|sota|outperform\w*|superior|groundbreaking|"
        r"significantly (better|improv\w*)|advances? the (field|state))\b", re.I),
    "GOAL_NOT_RESULT": re.compile(
        r"\b(address(es|ing)? (the |\w+ ){0,3}(challenges?|problems?|issues?|gaps?|limitations?)|"
        r"aims? to|seeks? to|we (propose|present|introduce)|"
        r"(this|the) (paper|work|study|chapter|article|survey|review|book|thesis|source) "
        r"(proposes|presents|introduces|explores|investigates|examines|reviews|describes|discusses|"
        r"surveys|outlines|provides an? (\w+ )?(overview|review|survey|investigation))|"
        r"is proposed|are proposed|a framework (for|to))\b", re.I),
    "VAGUE": re.compile(
        r"\b(various|a (wide|broad) (range|variety) of|many (applications|domains|problems|fields)|"
        r"numerous|several (applications|domains))\b", re.I),
}


def quality_flags(statement: str) -> list[str]:
    has_number = _has_number(statement)
    flags = []
    for name, pattern in _PATTERNS.items():
        if pattern.search(statement) and (name == "GOAL_NOT_RESULT" or not has_number):
            flags.append(name)
    return flags


def goal_statement(statement: str) -> bool:
    """True when the finding describes what the work sets out to do and gives no number:
    "The paper investigates how ...", "This chapter introduces ...". Fails without a model."""
    return not _has_number(statement) and bool(_PATTERNS["GOAL_NOT_RESULT"].search(statement))


GOAL_RATIONALE = ("Failed before checking: this describes what the work sets out to do, not a result "
                  "it reports, and gives no number. The verifier is told to fail these, so no model "
                  "call was spent on it.")


_SECOND_HAND = re.compile(
    r"\b(?:(?:prior|previous|earlier|past|existing|other)\s+(?:studies|work|research|literature|reports|findings)"
    r"|(?<!ablation )(?<!our )(?:studies|research|literature|evidence)\s+(?:suggest\w*|indicat\w*|have\s+(?:shown|found|demonstrated|reported))"
    r"|it\s+is\s+(?:well[- ]?)?(?:known|established|reported|shown)"
    r"|has\s+been\s+(?:shown|reported|demonstrated|established)|et\s+al\.)", re.I)
_ARGUMENT = re.compile(r"\b(?:we\s+(?:argue|contend|posit|believe|envision|advocate|call\s+for)"
                       r"|(?:lay|lays|laying|laid)\s+(?:the|a)\s+(?:conceptual\s+)?foundations?)\b", re.I)
_SETUP = re.compile(r"\b(?:is|are|was|were|be)\s+(?:(?:then|further|also)\s+)?"
                    r"(?:evaluated|tested|assessed|benchmarked|validated)\s+(?:on|against|using|with|in)\b", re.I)
_OUTCOME = re.compile(r"\b(?:outperform\w*|improv\w*|achiev\w*|better|worse|reduc\w*|increas\w*|"
                      r"decreas\w*|higher|lower|exceed\w*|surpass\w*|gains?|accura\w*|fail\w*|"
                      r"succe\w*|beat\w*|match\w*)\b", re.I)


def background_kind(quotation: str) -> str | None:
    if _SECOND_HAND.search(quotation):
        return "SECOND_HAND"
    if _ARGUMENT.search(quotation):
        return "ARGUMENT"
    if _SETUP.search(quotation) and not _OUTCOME.search(quotation):
        return "SETUP"
    return None


def background_quotes(quotations: list[str]) -> str | None:
    kinds = [background_kind(quotation) for quotation in quotations]
    return kinds[0] if kinds and all(kinds) else None


BACKGROUND_RATIONALE = "Failed before checking: the cited evidence is background, not a result ({kind})."


# Words that make a result conditional or second-hand. A claim with none of them whose quotation
# carries one ("can be bypassed" -> "were bypassed", "often fail" -> "fail") is stronger than its
# evidence. "May" the month (capital), "up to date" and negations ("could not find") are not hedges.
_HEDGES = re.compile(r"\b(?:(?i:can|might|could)(?!\s+not\b)|may(?!\s+not\b)|(?i:often|suggest(?:s|ed|ing)?|likely"
                     r"|possibly|potentially|up to(?!\s+date\b)))\b")


def dropped_hedges(statement: str, quotations: list[str]) -> list[str]:
    """Hedge words in the quotations, lower-case and sorted, when the statement uses no hedge at all
    (a claim that says "may" for a quoted "can" keeps its hedge)."""
    if _HEDGES.search(statement):
        return []
    return sorted({word.lower() for quotation in quotations for word in _HEDGES.findall(quotation)})


LABELS = {"SELF_PROMOTION": "pitch, no number", "GOAL_NOT_RESULT": "a goal, not a result",
          "VAGUE": "too vague to test"}


def describe(flags: list[str]) -> str:
    return ", ".join(LABELS[flag] for flag in flags)
