"""Level 1 verification: every quoted piece of evidence must really be in its source.

Plain text matching, no model. A claim the verifier passed is turned into FAIL when
any evidence it cites is not found in the cited source's text. Matching ignores case,
whitespace, typographic quotes/dashes and Unicode compatibility forms; an ellipsis in
a quotation splits it into fragments that must each appear, in order, as whole words
(never cut from inside a longer word such as "ineffective"). Quotes shorter
than three words (or ellipsis fragments shorter than two) prove nothing and fail.
"""
from __future__ import annotations

import re
import unicodedata

from .finding_quality import dropped_hedges
from .models import AuditOutput, AuditResult, AuditStatus, ResearchOutput, Source

_TRANSLATE = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                            "–": "-", "—": "-", "−": "-",
                            "‐": "-", "‑": "-", "‒": "-", "―": "-", " ": " "})
MIN_QUOTE_WORDS = 3      # a one-word "quote" such as "the" is found in any text
MIN_FRAGMENT_WORDS = 2   # each piece around an ellipsis must say something too
_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|…|\[\s*\.\.\.\s*\])\s*")
# arXiv abstracts keep their LaTeX ("achieving \textbf{57.8\%} ... 0.673 $\pm$ 0.28"); a researcher
# quoting the rendered text ("57.8%", "0.673 ± 0.28") quotes the source faithfully.
_LATEX_WRAPPER = re.compile(r"\\(?:textbf|textit|textrm|texttt|textsc|emph|mathrm|mathbf|mathit|text|underline)"
                            r"\s*\{([^{}]*)\}")
_LATEX_MATH = re.compile(r"(?<!\\)\$([^$\n]{1,200}?)(?<!\\)\$")
# "$p=0.0078$", "$\pm$", "$10^{3}$", "$n$" are math; "$5 million to $7" is two amounts of money.
_MATH_BODY = re.compile(r"[\\^_{}=<>]|^[A-Za-z]$")
# A word command ends where its letters end (\pm, not \pmod); an escaped character never needs that.
_LATEX_SYMBOL = re.compile(r"\\(?:(pm|times|approx|sim|leq|geq|le|ge|cdot)(?![A-Za-z])|([%&_#$]))")
_LATEX_SYMBOLS = {"pm": "±", "times": "×", "approx": "≈", "sim": "~", "leq": "≤", "geq": "≥", "le": "≤",
                  "ge": "≥", "cdot": "·", "%": "%", "&": "&", "_": "_", "#": "#", "$": "$"}


def _is_math(body: str) -> bool:
    return bool(_MATH_BODY.search(body)) and not (body[0].isdigit() and " " in body)


def unlatex(text: str) -> str:
    r"""Text with common inline LaTeX rendered: wrappers unwrapped, symbol commands as symbols,
    paired math dollars dropped ($\pm$ -> ±), an escaped \$ kept as $. Applied to quotation and
    source alike (config lean_checker)."""
    previous = None
    while previous != text:   # nested wrappers: \textbf{\emph{x}}
        previous, text = text, _LATEX_WRAPPER.sub(r"\1", text)
    text = _LATEX_MATH.sub(lambda match: match.group(1) if _is_math(match.group(1)) else match.group(0), text)
    return _LATEX_SYMBOL.sub(lambda match: _LATEX_SYMBOLS[match.group(1) or match.group(2)], text)


def normalize(text: str, *, latex: bool = False) -> str:
    text = unicodedata.normalize("NFKC", unlatex(text) if latex else text).translate(_TRANSLATE).casefold()
    return " ".join(text.split())


def _find_words(haystack: str, fragment: str, position: int) -> int:
    """First match at or after position that does not start or end inside a word:
    "effective in" must not be found inside "ineffective in"."""
    found = haystack.find(fragment, position)
    while found >= 0:
        end = found + len(fragment)
        if not ((fragment[0].isalnum() and found > 0 and haystack[found - 1].isalnum()) or
                (fragment[-1].isalnum() and end < len(haystack) and haystack[end].isalnum())):
            return found
        found = haystack.find(fragment, found + 1)
    return -1


def quote_in_source(quotation: str, content: str, *, latex: bool = False) -> bool:
    """latex: read inline LaTeX in either text as rendered (unlatex); config lean_checker."""
    haystack = normalize(content, latex=latex)
    position = 0
    fragments = [normalize(part, latex=latex) for part in _ELLIPSIS.split(quotation)]
    fragments = [part.strip(" \"'") for part in fragments if part.strip(" \"'")]
    if (not fragments or sum(len(part.split()) for part in fragments) < MIN_QUOTE_WORDS
            or any(len(part.split()) < MIN_FRAGMENT_WORDS for part in fragments)):
        return False   # too short to show anything was really quoted
    for fragment in fragments:
        found = _find_words(haystack, fragment, position)
        if found < 0:
            return False
        position = found + len(fragment)
    return True


def check_quotes(research: ResearchOutput, sources: list[Source], audit: AuditOutput, *, latex: bool = False,
                 hedges: bool = False) -> tuple[AuditOutput, list[tuple[str, str]]]:
    """Return the audit with unsupported PASSes turned into FAIL, and (claim, evidence) misses.
    latex: as in quote_in_source. hedges: a PASS whose claim leaves out a hedge word its own
    quotations use ("can", "often", "suggest") is FAIL too (config lean_checker)."""
    content = {source.source_id: source.content for source in sources}
    evidence = {item.evidence_id: item for item in research.evidence}
    claims = {claim.claim_id: claim for claim in research.claims}
    misses: list[tuple[str, str]] = []
    results = []
    for result in audit.results:
        claim = claims.get(result.claim_id)
        missing = [] if claim is None or result.status is not AuditStatus.PASS else [
            eid for eid in claim.evidence_ids
            if eid not in evidence or not quote_in_source(evidence[eid].quotation,
                                                          content.get(evidence[eid].source_id, ""), latex=latex)]
        if missing:
            misses.extend((result.claim_id, eid) for eid in missing)
            result = result.model_copy(update={
                "status": AuditStatus.FAIL,
                "rationale": f"Quote check: evidence {', '.join(missing)} is not in the source text. "
                             f"(Verifier had said PASS: {result.rationale})"})
        elif hedges and result.status is AuditStatus.PASS and (dropped := dropped_hedges(
                claim.statement, [evidence[eid].quotation for eid in claim.evidence_ids])):
            result = result.model_copy(update={
                "status": AuditStatus.FAIL,
                "rationale": f"Hedge check: the quotation says {', '.join(repr(w) for w in dropped)} and the "
                             f"claim leaves it out, so it claims more than the source. "
                             f"(Verifier had said PASS: {result.rationale})"})
        results.append(result)
    return AuditOutput(results=results), misses


PRECHECK_RATIONALE = ("Failed before checking: evidence {ids} is not in the source text, so this claim "
                      "could never pass the quote check. No model call was spent on it.")


def precheck_quotes(research: ResearchOutput, sources: list[Source]
                    ) -> tuple[ResearchOutput, list[AuditResult], list[tuple[str, str]]]:
    """The same quote check (LaTeX read as rendered), before the verifier (config lean_checker).

    check_quotes turns every PASS whose quote is missing into FAIL, so such a claim can never
    pass (the verifier could only leave it FAIL or unresolved): it is failed here instead of being
    sent. Returns the research left to check (every evidence item kept, so the verifier may still
    name any of them as contradicting), a FAIL result per claim taken out, and the (claim,
    evidence) misses.
    """
    content = {source.source_id: source.content for source in sources}
    evidence = {item.evidence_id: item for item in research.evidence}
    found = {eid: quote_in_source(item.quotation, content.get(item.source_id, ""), latex=True)
             for eid, item in evidence.items()}
    kept, failed, misses = [], [], []
    for claim in research.claims:
        missing = [eid for eid in claim.evidence_ids if not found.get(eid, False)]
        if not missing:
            kept.append(claim)
            continue
        misses.extend((claim.claim_id, eid) for eid in missing)
        failed.append(AuditResult(claim_id=claim.claim_id, status=AuditStatus.FAIL,
                                  rationale=PRECHECK_RATIONALE.format(ids=", ".join(missing))))
    return research.model_copy(update={"claims": kept}), failed, misses


_NEGATION = re.compile(r"\b(?:not|no|never|none|neither|nor|without|cannot|fail(?:s|ed)? to)\b|n't\b")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
# Kept as words even though short or stopwords: changing or dropping one changes what a claim says.
_MEANING_WORDS = frozenset("not no never none neither nor without cannot "
                           "all some most only each every both either few many more less fewer over under than "
                           "can could may might must should would will".split())
MIN_NEAR_QUOTE_WORDS = 3   # "accuracy improved" is in many quotes that say more than that


def _numbers(text: str) -> set[str]:
    return set(_NUMBER.findall(_THOUSANDS.sub("", normalize(text))))


def _content_words(text: str) -> list[str]:
    """Words that carry meaning, in order: every word that is not a stopword, however short ("by"
    and "to" differ), numbers with their sign and any unit written onto them ("-5%", "100ms"), and the negations,
    quantifiers, comparisons and modals among the stopwords."""
    from .stopwords import STOPWORDS
    text = _THOUSANDS.sub("", normalize(text)).replace("n't", " not")
    return [w for w in re.findall(r"(?:(?<!\w)[-+])?\d+(?:\.\d+)?[^\W\d_]*%?|\w+", text, flags=re.UNICODE)
            if w in _MEANING_WORDS or w not in STOPWORDS]


def near_quote_claims(research: ResearchOutput, sources: list[Source]) -> set[str]:
    """Find near-verbatim claims with valid, hedged cited quotations (config near_quote_pass).

    Such a claim skips the verifier, so "near" is strict: the claim's content words (numbers,
    negations, quantifiers, comparisons and modals included) must be exactly those of one cited
    quote, in the same order. A changed word ("reduced" for "improved", "all" for "some"), swapped
    roles ("B beats A" for "A beats B"), a changed number, or a dropped "not", "only" or "In mice,"
    goes to the verifier instead. The claim must also say "not" exactly when the quote does, and
    keep the quote's hedges."""
    content = {source.source_id: source.content for source in sources}
    evidence = {item.evidence_id: item for item in research.evidence}
    passed = set()
    for claim in research.claims:
        items = [evidence.get(eid) for eid in claim.evidence_ids]
        if not items or any(item is None or not quote_in_source(item.quotation, content.get(item.source_id, ""))
                            for item in items):
            continue
        quotes = [item.quotation for item in items]
        terms = _content_words(claim.statement)
        negated = bool(_NEGATION.search(normalize(claim.statement)))
        if len(terms) >= MIN_NEAR_QUOTE_WORDS and not dropped_hedges(claim.statement, quotes) and any(
                _content_words(quote) == terms
                and _numbers(claim.statement) <= _numbers(quote)
                and bool(_NEGATION.search(normalize(quote))) == negated for quote in quotes):
            passed.add(claim.claim_id)
    return passed
