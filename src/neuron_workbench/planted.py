"""How many bad claims does plain code stop, with no AI model involved?

    neuron-planted examples/planted_claims.json
    python -m neuron_workbench.planted examples/planted_claims.json

Runs a fixed, labelled set of claims through the real pipeline with a stand-in checker that says
PASS to everything. So whatever is stopped was stopped by plain code, and whatever gets through is
what the checker model is there for. The four optional checks are on: hedge and quote pre-check
(lean_checker), names (entity_gate), background (result_gate) and text aimed at an AI
(injection_gate). Every mistake is printed, not only the totals.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
import tempfile
from pathlib import Path

from .config import AppConfig
from .models import Provenance, Source
from .offline import OFFLINE_MODEL
from .orchestrator import Orchestrator

KINDS = ("invented quote", "number changed in the quote", "hedge dropped", "goal stated as a result",
         "name not in the paper", "real quote, wrong claim")


class _Claims:
    """Stand-in researcher: hands over one passage's claims."""
    last_usage = last_completion = None

    def __init__(self, passage: str, claims: list[dict]):
        self.reply = {"evidence": [], "claims": []}
        for claim in claims:
            ids = [f"{claim['id']}-{n}" for n in range(1, len(claim["quotes"]) + 1)]
            self.reply["evidence"] += [{"evidence_id": eid, "source_id": passage, "quotation": quote}
                                       for eid, quote in zip(ids, claim["quotes"])]
            self.reply["claims"].append({"claim_id": claim["id"], "statement": claim["claim"],
                                         "source_ids": [passage], "evidence_ids": ids, "confidence": 0.5})

    def generate(self, system: str, user: str, response_model):
        self.last_completion = json.dumps(self.reply)
        return response_model.model_validate(self.reply)


class _YesToEverything:
    """Stand-in checker: PASS for every claim it is sent."""
    last_usage = last_completion = None

    def generate(self, system: str, user: str, response_model):
        sent = json.loads(user.split("CLAIMS TO CHECK", 1)[1].split("\n", 1)[1].strip().splitlines()[0])
        reply = {"results": [{"claim_id": claim["claim_id"], "status": "PASS", "rationale": "Says yes to everything."}
                             for claim in sent]}
        self.last_completion = json.dumps(reply)
        return response_model.model_validate(reply)


def measure(data: dict) -> list[dict]:
    """One row per claim, in the file's order: id, kind, claim, whether it was stopped, and why."""
    endpoint = {"provider": "llamacpp", "endpoint": "http://127.0.0.1:8080", "model": OFFLINE_MODEL}
    config = AppConfig(researcher=endpoint, verifier=endpoint, lean_checker=True, entity_gate=True,
                       result_gate=True, injection_gate=True)
    outcome = {}
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "prompts").mkdir()
        for role in ("researcher", "verifier"):
            (root / "prompts" / f"{role}.md").write_text("Stand-in: this text is not used.", encoding="utf-8")
        for passage, text in data["passages"].items():
            claims = [claim for claim in data["claims"] if claim["passage"] == passage]
            source = Source(source_id=passage, title="Invented passage", content=text, provenance=Provenance(
                content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest()))
            run = Orchestrator(root, config, _Claims(passage, claims), _YesToEverything()).run(
                "What did this study find?", [source])
            audit = json.loads((root / "runs" / run.run_id / "audit.json").read_text(encoding="utf-8"))
            outcome |= {item["claim_id"]: item for item in audit["results"]}
    return [{"id": claim["id"], "kind": claim["kind"], "claim": claim["claim"],
             "stopped": outcome[claim["id"]]["status"] != "PASS", "reason": outcome[claim["id"]]["rationale"]}
            for claim in data["claims"]]


def lines(rows: list[dict]) -> list[str]:
    good = [row for row in rows if row["kind"] == "faithful"]
    bad = [row for row in rows if row["kind"] != "faithful"]
    out = ["Plain-code checks only. No AI model judged anything: the stand-in checker says PASS to every claim.", "",
           f"Bad claims stopped: {sum(r['stopped'] for r in bad)} of {len(bad)}"]
    for kind in KINDS:
        group = [row for row in bad if row["kind"] == kind]
        out.append(f"  {kind}: {sum(r['stopped'] for r in group)} of {len(group)}")
    out.append(f"Good claims wrongly stopped: {sum(r['stopped'] for r in good)} of {len(good)}")
    missed, wrong = [r for r in bad if not r["stopped"]], [r for r in good if r["stopped"]]
    if missed:
        out += ["", "Bad claims that got through (these need the checker model or a person):"]
        out += [f"  {r['id']} ({r['kind']}): {r['claim']}" for r in missed]
    if wrong:
        out += ["", "Good claims wrongly stopped:"]
        out += [f"  {r['id']}: {r['claim']}\n      {r['reason']}" for r in wrong]
    return out + ["", "A small set of invented passages. It says nothing about any AI model, real papers, or "
                      "kinds of mistakes nobody planted."]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="neuron-planted", description=__doc__.splitlines()[0])
    parser.add_argument("file", nargs="?", type=Path, default=Path("examples/planted_claims.json"),
                        help="labelled claims (default: examples/planted_claims.json)")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(errors="replace")
    try:
        rows = measure(json.loads(args.file.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError) as error:
        print(f"neuron-planted: could not use {args.file}: {error}", file=sys.stderr)
        return 1
    print("\n".join(lines(rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
