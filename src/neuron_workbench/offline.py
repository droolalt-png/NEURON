"""Offline demo: the real pipeline with two stand-in models, no AI, network or key.

    neuron-run "What accuracy was measured?" examples/paper.txt
    python -m neuron_workbench.offline "What accuracy was measured?" examples/paper.txt

The stand-ins are deterministic and deliberately simple. They are not models and prove
nothing about a claim; they exist so the rest of the pipeline (sentence index, citation
resolution, verifier input, quote check, run folder) can be run and inspected anywhere.

- researcher: for each source, cites the one sentence sharing the most words with the
  question, by sentence ID, and states that sentence as the claim.
- verifier: PASS when the claim's text appears in a cited source exactly and shares a word with
  the question, else FAIL.

Everything after them is the same code the desktop app runs. In particular the quote check
still applies: a cited passage under three words fails even when the stand-in says PASS.
For real models, use the `neuron-workbench` command with a models.toml (llama.cpp or Ollama).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import re
import sys
from pathlib import Path

from .config import AppConfig
from .models import Provenance, Source
from .orchestrator import Orchestrator
from .sentence_evidence import SentenceIndex
from .stopwords import STOPWORDS

OFFLINE_MODEL = "offline-stand-in"
_WORD = re.compile(r"\w+", re.UNICODE)
_SHORT_WORDS = 1   # single letters do not count toward a match; stopwords never do


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) > _SHORT_WORDS and w not in STOPWORDS}


class _Shared:
    def __init__(self) -> None:
        self.claims: dict[str, tuple[str, str]] = {}   # claim_id -> (statement, source_id)
        self.unrelated: set[str] = set()   # claims sharing no word with the question


class OfflineResearcher:
    """Stand-in researcher: cites the sentence that best matches the question."""

    last_usage = None

    def __init__(self, question: str, sources: list[Source], shared: _Shared):
        self.question, self.sources, self.shared = question, sources, shared
        self.last_completion: str | None = None

    def generate(self, system: str, user: str, response_model):
        wanted = _words(self.question)
        evidence, claims = [], []
        for n, source in enumerate(self.sources, 1):
            index = SentenceIndex(source.source_id, source.content)
            best = max(index.sentences, key=lambda s: (len(wanted & _words(s.text)), -s.start))
            if not wanted & _words(best.text):
                self.shared.unrelated.add(f"C{n}")
            evidence.append({"evidence_id": f"E{n}", "source_id": source.source_id,
                             "sentence_ids": [best.sentence_id]})
            claims.append({"claim_id": f"C{n}", "statement": best.text,
                           "source_ids": [source.source_id], "evidence_ids": [f"E{n}"],
                           "confidence": 0.5})
            self.shared.claims[f"C{n}"] = (best.text, source.source_id)
        payload = {"evidence": evidence, "claims": claims}
        self.last_completion = json.dumps(payload, ensure_ascii=False)
        return response_model.model_validate(payload)


class OfflineVerifier:
    """Stand-in verifier: PASS only when the claim is word for word in its source."""

    last_usage = None

    def __init__(self, sources: list[Source], shared: _Shared):
        self.content = {source.source_id: source.content for source in sources}
        self.shared = shared
        self.last_completion: str | None = None

    def generate(self, system: str, user: str, response_model):
        # Only the claims sent: the injection gate fails some before any verifier sees them. The last
        # heading is the pipeline's own, because the JSON under it has no real line breaks.
        research = user.rsplit("\n## PROVISIONAL RESEARCH\n", 1)[1]
        sent = json.JSONDecoder().raw_decode(research, research.index("{"))[0]
        results = []
        for claim_id in (claim["claim_id"] for claim in sent["claims"]):
            statement, source_id = self.shared.claims[claim_id]
            if claim_id in self.shared.unrelated:
                results.append({"claim_id": claim_id, "status": "FAIL", "rationale":
                                "Offline stand-in: no sentence in this source shares a word with the question."})
                continue
            found = statement in self.content.get(source_id, "")
            results.append({"claim_id": claim_id, "status": "PASS" if found else "FAIL",
                            "rationale": ("Offline stand-in: the claim is this exact sentence of the source."
                                          if found else "Offline stand-in: claim text not found in the source.")})
        payload = {"results": results}
        self.last_completion = json.dumps(payload, ensure_ascii=False)
        return response_model.model_validate(payload)


def offline_config() -> AppConfig:
    endpoint = {"provider": "llamacpp", "endpoint": "http://127.0.0.1:8080", "model": OFFLINE_MODEL}
    return AppConfig(researcher=endpoint, verifier=endpoint, sentence_citations=True,
                     injection_gate=True)


def read_sources(paths: list[Path]) -> list[Source]:
    sources, seen = [], set()
    for path in paths:
        content = SentenceIndex.from_file(path).content   # UTF-8, line endings kept
        source_id = path.stem or "source"
        while source_id in seen:
            source_id += "_"
        seen.add(source_id)
        sources.append(Source(source_id=source_id, title=path.name, content=content,
                              provenance=Provenance(content_hash="recomputed")))
    return sources


def run_offline(question: str, paths: list[Path], root: Path):
    for role in ("researcher", "verifier"):
        if not (root / "prompts" / f"{role}.md").is_file():
            raise FileNotFoundError(f"{root / 'prompts' / (role + '.md')} not found; run from the "
                                    "repository folder or pass --root")
    sources = read_sources(paths)
    shared = _Shared()
    orchestrator = Orchestrator(root, offline_config(), OfflineResearcher(question, sources, shared),
                                OfflineVerifier(sources, shared))
    return orchestrator.run(question, sources)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="neuron-run",
        description="Run Neuron's pipeline on text files with offline stand-in models "
                    "(no AI, network or key). Writes runs/<run id>/ under --root.")
    parser.add_argument("question")
    parser.add_argument("files", metavar="FILE", nargs="+", type=Path, help="UTF-8 text file(s)")
    parser.add_argument("--root", type=Path, default=Path.cwd(),
                        help="folder holding prompts/; runs/ and cache/ are written here (default: .)")
    args = parser.parse_args(argv)
    with contextlib.suppress(AttributeError, ValueError):   # a Windows console may lack a character
        sys.stdout.reconfigure(errors="replace")
    try:
        run = run_offline(args.question, args.files, args.root.resolve())
    except Exception as error:   # one clear line, not a traceback
        print(f"neuron-run: {error}", file=sys.stderr)
        return 1
    folder = args.root.resolve() / "runs" / run.run_id
    print(f"{run.status}: {run.run_id} (offline stand-in models)")
    final = folder / "final.md"
    if final.is_file():
        print(final.read_text(encoding="utf-8-sig"))
    print(f"Run folder: {folder}")
    if run.status == "COMPLETED":
        print(f"See it as a web page: python -m neuron_workbench.proof_page \"{folder}\" --open")
    return 0 if run.status == "COMPLETED" else 1


if __name__ == "__main__":
    sys.exit(main())
