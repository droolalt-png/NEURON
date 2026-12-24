"""One saved run as one HTML file: pick a claim and see the exact words it rests on.

    python -m neuron_workbench.proof_page                 # the newest run
    python -m neuron_workbench.proof_page RUN-… --open    # one run, then open it in the browser

Read-only over the run's records; it only adds proof.html to the run folder (or --out). No model
call and no network: the page loads nothing, and its content policy blocks anything a paper's text
might try to load or run. Every quotation is looked up again when the page is made. One that is
not in the source is reported as missing, never replaced by the nearest match.

The page holds the full text Neuron read, so check the paper's licence before sharing it.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import json
import re
import sys
import unicodedata
import webbrowser
from html import escape
from pathlib import Path

from .config import default_config_path, runs_path
from .context import _latex_pattern, _locate
from .offline import OFFLINE_MODEL
from .quote_check import _ELLIPSIS, _TRANSLATE, normalize, quote_in_source

MARKER = "<!-- neuron proof page -->"   # the only kind of file this command may replace

STYLE = """
:root{color-scheme:light dark;--bg:#f7f7f4;--card:#fff;--ink:#1d2320;--dim:#5a645f;--line:#d5dad6;
--pass:#17633a;--fail:#a32020;--unsure:#7a5200;--mark:#e4ebe6;--hit:#ffd84d;--hitink:#1d2320}
@media(prefers-color-scheme:dark){:root{--bg:#151917;--card:#1e2421;--ink:#e8ece9;--dim:#a3aea8;
--line:#38413c;--pass:#74d39c;--fail:#ff9a93;--unsure:#f0c25e;--mark:#2d3933}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
header,main{max-width:1280px;margin:auto;padding:20px}
header{padding-bottom:0}h1{font-size:1.5rem;line-height:1.25;margin:0 0 8px;overflow-wrap:anywhere}
h2{font-size:1.05rem;margin:0 0 10px}h3{font-size:1rem;margin:0 0 4px;overflow-wrap:anywhere}
p{margin:0 0 8px}.dim{color:var(--dim);font-size:.875rem;overflow-wrap:anywhere}
.note{border:1px solid var(--line);border-radius:6px;background:var(--card);padding:10px 14px;margin:12px 0}
.warn{border-color:var(--unsure)}
main{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,7fr);gap:24px;align-items:start}
.claim{display:block;width:100%;text-align:left;font:inherit;color:inherit;background:var(--card);
border:1px solid var(--line);border-radius:6px;padding:12px 14px;cursor:pointer;overflow-wrap:anywhere}
.claim:focus-visible{outline:3px solid var(--hit);outline-offset:2px}
.claim[aria-pressed=true]{border-color:var(--ink);box-shadow:inset 0 0 0 1px var(--ink)}
.claim span{display:block}.verdict{font-weight:700;font-size:.875rem}
.PASS{color:var(--pass)}.FAIL{color:var(--fail)}.UNCERTAIN,.NONE{color:var(--unsure)}
.why{padding:8px 14px 18px}.why ul{margin:4px 0 0;padding-left:18px}.why li{margin-bottom:6px;overflow-wrap:anywhere}
.source{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:16px;margin-bottom:16px}
.text{white-space:pre-wrap;overflow-wrap:anywhere;margin-top:12px}
@media(min-width:861px){#sources{position:sticky;top:12px;max-height:calc(100vh - 24px);overflow:auto}}
mark{background:var(--mark);color:inherit;scroll-margin:80px}mark.on{background:var(--hit);color:var(--hitink)}
@media(max-width:860px){main{grid-template-columns:minmax(0,1fr)}}
"""

SCRIPT = """
const claims=[...document.querySelectorAll('.claim')],marks=[...document.querySelectorAll('mark')];
function pick(claim,move){
  const ids=claim.dataset.e.split(' ');
  claims.forEach(c=>c.setAttribute('aria-pressed',String(c===claim)));
  marks.forEach(m=>m.classList.toggle('on',m.dataset.e.split(' ').some(e=>ids.includes(e))));
  const first=marks.find(m=>m.classList.contains('on'));
  if(move&&first)first.scrollIntoView({block:'center'});
}
claims.forEach(c=>c.addEventListener('click',()=>pick(c,true)));
if(claims.length)pick(claims[0],false);
"""


def _json(path: Path, default):
    """A run record, or `default` when it is missing, cut off or another shape."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default
    return value if default is None or isinstance(value, type(default)) else default


def _damaged(folder: Path) -> list[str]:
    """The run records that exist but cannot be read as JSON of the expected kind."""
    kinds = {"run.json": dict, "task.json": dict, "sources.json": list, "evidence.json": list,
             "claims.json": list, "audit.json": dict, "harness.json": dict}
    return [name for name, kind in kinds.items()
            if (folder / name).exists() and not isinstance(_json(folder / name, None), kind)]


def _show(text) -> str:
    """Text made safe for the page: markup escaped, invisible and direction-changing characters named."""
    return escape("".join(
        f"[U+{ord(c):04X}]" if unicodedata.category(c) in ("Cc", "Cf", "Cs") and c not in "\n\r\t" else c
        for c in str(text)))


def _whole_words(start: int, end: int, content: str) -> bool:
    return not ((start > 0 and content[start].isalnum() and content[start - 1].isalnum()) or
                (end < len(content) and content[end - 1].isalnum() and content[end].isalnum()))


def locate(quotation: str, content: str, *, latex: bool = False) -> tuple[int, int] | None:
    """Where the quotation sits in content, as whole words; None when that cannot be pinned down.
    A quotation shortened with an ellipsis spans its parts, in order, as tightly as they allow."""
    parts = [part.translate(_TRANSLATE).strip(" \"'") for part in _ELLIPSIS.split(quotation)]
    parts = [part for part in parts if part]
    if len(parts) < 2 or quotation in content:
        return _locate_words(quotation, content, latex)
    text = content.translate(_TRANSLATE)   # one character to one, so positions hold
    finders = [_finder(part, text, latex) for part in parts]
    best, first, later = None, finders[0](0), [None] * (len(parts) - 1)
    while first is not None:
        end = first[1]
        for n, find in enumerate(finders[1:]):
            if later[n] is None or later[n][0] < end:   # else the place already found is still the next one
                later[n] = find(end)
            if later[n] is None:
                return best
            end = later[n][1]
        if best is None or end - first[0] < best[1] - best[0]:
            best = first[0], end
        first = finders[0](first[0] + 1)
    return best


def _finder(part: str, text: str, latex: bool):
    """A search for one part of a shortened quotation, as whole words, from a given position on."""
    pattern = re.compile(r"\s+".join(map(re.escape, part.split())), re.IGNORECASE)
    if latex and pattern.search(text) is None:
        pattern = re.compile(_latex_pattern(" ".join(part.split())), re.IGNORECASE)

    def find(position: int) -> tuple[int, int] | None:
        while (match := pattern.search(text, position)) is not None:
            if match.end() > match.start() and _whole_words(*match.span(), text):
                return match.span()
            position = match.start() + 1
        return None
    return find


def _locate_words(quotation: str, content: str, latex: bool) -> tuple[int, int] | None:
    offset = 0
    while (span := _locate(quotation, content[offset:], latex=latex)) is not None:
        start, end = span[0] + offset, span[1] + offset
        if end <= start:
            return None
        if _whole_words(start, end, content):
            return start, end
        offset = start + 1   # "effective in" inside "ineffective in": look further on
    return None


def _cited_spans(folder: Path, content: dict[str, str]) -> dict[str, tuple[int, int]]:
    """Evidence ID to its place, from the sentence IDs the researcher cited. Only when every
    sentence in the saved index still matches the saved text."""
    sentences = {}
    for index in _json(folder / "sentence_index.json", []):
        for item in index.get("sentences", []):
            sentences[index["source_id"], item["sentence_id"]] = item
    spans = {}
    for item in _json(folder / "sentence_research.json", {}).get("evidence", []):
        source_id = item["source_id"]
        cited = [sentences.get((source_id, sentence_id)) for sentence_id in item["sentence_ids"]]
        if cited and all(s and content.get(source_id, "")[s["start"]:s["end"]] == s["text"] for s in cited):
            spans[item["evidence_id"]] = (min(s["start"] for s in cited), max(s["end"] for s in cited))
    return spans


def _check(item: dict, content: str, cited: tuple[int, int] | None, latex: bool
           ) -> tuple[tuple[int, int] | None, str]:
    """The quotation's place in the source, and what looking it up again showed."""
    quotation = item["quotation"]
    if not quote_in_source(quotation, content, latex=latex):
        words = normalize(quotation, latex=latex)
        if words and words in normalize(content, latex=latex):
            return None, "In the source, but too short or cut inside a word, so it proves nothing."
        return None, "Not found in the source. Nothing is highlighted for it."
    if cited is not None and content[cited[0]:cited[1]] == quotation:
        return cited, "Found in the source, at the sentence the researcher cited."
    span = locate(quotation, content, latex=latex)
    if span is None:
        return None, "Found in the source, but its exact place could not be pinned down."
    if "..." in quotation or "…" in quotation:
        return span, "Found in the source. The highlight includes the words the quotation left out."
    if locate(quotation, content[span[1]:], latex=latex) is not None:
        return span, "Found in the source more than once. The first place is highlighted."
    return span, "Found in the source."


def _marked(content: str, spans: dict[str, tuple[int, int]]) -> str:
    """The whole text, cut wherever a highlight starts or ends so overlapping quotations both stay whole."""
    cuts = sorted({0, len(content), *(edge for span in spans.values() for edge in span)})
    out = []
    for start, end in zip(cuts, cuts[1:]):
        ids = [eid for eid, span in spans.items() if span[0] <= start and end <= span[1]]
        text = _show(content[start:end])
        out.append(f'<mark data-e="{escape(" ".join(ids))}">{text}</mark>' if ids else text)
    return "".join(out)


def _token(text: str) -> str:
    return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode("utf-8")).digest()).decode("ascii") + "'"


def _verdict(result: dict | None) -> str:
    return result["status"] if result and result.get("status") in ("PASS", "FAIL", "UNCERTAIN") else "NONE"


def render(folder: Path) -> str:
    """The run in `folder` as one self-contained HTML page."""
    run = _json(folder / "run.json", {})
    question = _json(folder / "task.json", {}).get("question", "Question not recorded")
    sources = _json(folder / "sources.json", [])
    evidence = _json(folder / "evidence.json", [])
    claims = _json(folder / "claims.json", [])
    audit = {r["claim_id"]: r for r in _json(folder / "audit.json", {}).get("results", [])}
    parts = _json(folder / "harness.json", {}).get("components", {})
    settings = parts.get("settings", {})
    models = [parts.get(role, {}).get("model", "not recorded") for role in ("researcher_model", "verifier_model")]
    latex = settings.get("lean_checker") is True
    content = {s["source_id"]: s["content"] for s in sources}
    cited = _cited_spans(folder, content)

    # Page-wide evidence numbers: a model's own ID may hold spaces, which would split data-e.
    keys = {item["evidence_id"]: f"E{n}" for n, item in enumerate(evidence, 1)}
    quotes = {item["evidence_id"]: item for item in evidence}
    checks = {eid: _check(item, content.get(item["source_id"], ""), cited.get(eid), latex)
              for eid, item in quotes.items()}

    verdicts = [_verdict(audit.get(claim["claim_id"])) for claim in claims]
    counts = (f"{verdicts.count('PASS')} passed, {verdicts.count('FAIL')} failed, "
              f"{verdicts.count('UNCERTAIN')} uncertain"
              + (f", {verdicts.count('NONE')} without a verdict" if "NONE" in verdicts else ""))

    cards = []
    for claim, verdict in zip(claims, verdicts):
        result = audit.get(claim["claim_id"], {})
        items = []
        for eid in claim["evidence_ids"]:
            item = quotes.get(eid)
            items.append(f"<li>“{_show(item['quotation'])}”<br><span class=\"dim\">{_show(checks[eid][1])}</span></li>"
                         if item else f"<li>{_show(eid)}: this evidence was not saved.</li>")
        against = [f"<li>“{_show(quotes[eid]['quotation'])}”</li>"
                   for eid in result.get("contradictory_evidence_ids", []) if eid in quotes]
        ids = " ".join(keys[eid] for eid in claim["evidence_ids"] if eid in keys)
        cards.append(
            f'<button type="button" class="claim" aria-pressed="false" data-e="{escape(ids)}">'
            f'<span class="verdict {verdict}">{"NO VERDICT" if verdict == "NONE" else verdict} '
            f'· {_show(claim["claim_id"])}</span><span>{_show(claim["statement"])}</span></button>'
            f'<div class="why"><p>{_show(result.get("rationale", "The run saved no verdict for this claim."))}</p>'
            f'<p class="dim">Quotations, looked up again for this page:</p><ul>{"".join(items)}</ul>'
            + (f'<p class="dim">Evidence marked as pointing the other way:</p><ul>{"".join(against)}</ul>'
               if against else "") + "</div>")

    shown = []
    for source in sources:
        spans = {keys[eid]: checks[eid][0] for eid, item in quotes.items()
                 if item["source_id"] == source["source_id"] and checks[eid][0]}
        saved = source.get("provenance", {}).get("content_hash", "")
        intact = hashlib.sha256(source["content"].encode("utf-8")).hexdigest() == saved
        origin = source.get("provenance", {}).get("url")
        shown.append(
            f'<section class="source"><h3>{_show(source["title"])}</h3>'
            + (f'<p class="dim">{_show(origin)}</p>' if origin else "")
            + (f'<p class="dim">Text SHA-256 {_show(saved[:16])}…, matches the saved text.</p>' if intact else
               '<p class="note warn">This text does not match its saved hash, so it may have changed since the run.</p>')
            + f'<div class="text">{_marked(source["content"], spans)}</div></section>')

    damaged = _damaged(folder)
    notes = []
    if damaged:
        notes.append(f"<b>Some of this run's records could not be read: {', '.join(damaged)}.</b> "
                     "This page is incomplete.")
    if OFFLINE_MODEL in models:
        notes.append("<b>No AI judged this run.</b> It used simple stand-in models: PASS only means the claim "
                     "is copied word for word from the source, not that it answers the question.")
    if run.get("status") != "COMPLETED":
        notes.append(f"<b>This run did not complete</b> (status: {_show(run.get('status', 'not recorded'))}). "
                     + _show(run.get("error") or ""))
    gate = settings.get("injection_gate")
    state = "on" if gate is True else "off" if gate is False else "not recorded"

    no_claims = ("<p>The claims could not be read.</p>" if "claims.json" in damaged else
                 "<p>No claims were saved for this run.</p>")
    policy = f"default-src 'none'; script-src {_token(SCRIPT)}; style-src {_token(STYLE)}"
    return (
        f'<!DOCTYPE html>\n{MARKER}\n<html lang="en"><head><meta charset="utf-8">'
        f'<meta http-equiv="Content-Security-Policy" content="{policy}">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>Proof page: {_show(question)}</title><style>{STYLE}</style></head><body><header>"
        f'<p class="dim">Neuron proof page</p><h1>{_show(question)}</h1><p><b>{counts}</b></p>'
        f'<p class="dim">Run {_show(run.get("run_id", folder.name))} · researcher {_show(models[0])} · '
        f"verifier {_show(models[1])} · guard against text aimed at an AI: {state}</p>"
        + "".join(f'<p class="note warn">{note}</p>' for note in notes)
        + '<p class="note">PASS means the verifier accepted the claim and its quotations were in the source. '
        "It does not mean the finding is true. This file contains the full text Neuron read, so check the "
        "paper's licence before you share it.</p></header><main>"
        f'<section><h2>Claims</h2>{"".join(cards) or no_claims}</section>'
        f'<div id="sources" tabindex="0" role="region" aria-label="Source text"><h2>Source text</h2>{"".join(shown) or "<p>No source text was saved for this run.</p>"}</div>'
        f"</main><script>{SCRIPT}</script></body></html>\n")


def _newest(runs: Path) -> Path | None:
    folders = [path for path in runs.glob("RUN-*") if (path / "task.json").is_file()] if runs.is_dir() else []
    # The name starts with the UTC second; the task's own time orders runs within one second.
    return max(folders, default=None, key=lambda path: (
        path.name[:20], str(_json(path / "task.json", {}).get("created_at", "")), path.name))


def _refusal(target: Path) -> str | None:
    """Why the page must not be written to `target` (links already resolved), or None."""
    if target.suffix.lower() != ".html" or ":" in target.name:   # "audit.json:x.html" is a Windows stream
        return "the page's file name must end in .html and hold no colon"
    if target.exists():
        try:
            with target.open(encoding="utf-8", errors="replace") as handle:
                if MARKER not in handle.read(200):
                    return "a file that is not a proof page is already there"
        except OSError as error:
            return str(error)
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", nargs="?", help="run ID or run folder (default: the newest run)")
    parser.add_argument("--root", type=Path, default=Path("."), help="Neuron's app folder (default: here)")
    parser.add_argument("--out", type=Path, help="where to write the page (default: proof.html in the run folder)")
    parser.add_argument("--open", action="store_true", help="open the page in your browser")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):   # a Windows console or pipe may lack a character of the path
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(errors="replace")
    runs = runs_path(args.root, default_config_path(args.root))
    if args.run:
        folder = runs / args.run if (runs / args.run).is_dir() else Path(args.run)
    else:
        folder = _newest(runs)
    if folder is None or not (folder / "task.json").is_file():
        print(f"No saved run {args.run or 'yet'} in {runs}. Name a run folder, or pass --root.", file=sys.stderr)
        return 1
    try:
        page = render(folder)
    except (LookupError, TypeError, AttributeError, ValueError) as error:
        print(f"The records in {folder} are not in a shape this page can read ({type(error).__name__}: {error}).",
              file=sys.stderr)
        return 1
    target = (args.out or folder / "proof.html").resolve()
    if reason := _refusal(target):
        print(f"Not written to {target}: {reason}.", file=sys.stderr)
        return 1
    try:
        target.write_text(page, encoding="utf-8", newline="\n")
    except OSError as error:
        print(f"Could not write {target}: {error}", file=sys.stderr)
        return 1
    print(f"Proof page: {target}")
    if args.open:
        webbrowser.open(target.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
