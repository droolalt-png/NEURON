# Neuron core

[![tests](https://github.com/droolalt-png/neuron/actions/workflows/tests.yml/badge.svg)](https://github.com/droolalt-png/neuron/actions/workflows/tests.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Neuron reads research papers with small local AI models and keeps only the findings it can
trace back to the paper's own words. This repository is the core of that pipeline, and it
runs on any computer with Python, with no AI model, network or key.

## How it works

```
paper ──► sentence index (s1, s2, ...)
      ──► researcher model: findings, each citing sentence IDs
      ──► plain code: IDs become the exact quoted text
      ──► verifier model: does each quote support its finding?
      ──► plain code: every quote is in the paper and long enough; text aimed at the models is refused
      ──► run folder: every input, output and decision saved as files
```

Design choices:

- **Small local models, checked by code.** A model may propose; plain code decides whether a
  quote exists, so a finding cannot cite text the paper never said.
- **Version-bound citations.** A citation names the exact text it was made against, so a
  changed source cannot silently keep an old citation.
- **Fail closed.** A quote that is not in the paper, or a goal stated as a result, fails
  whatever the verifier says.
- **Everything is auditable.** Each run writes its prompts, replies and checks to disk.

## Try it in two minutes, no AI needed

Needs Python 3.11 or newer.

```sh
git clone https://github.com/droolalt-png/neuron
cd neuron
python -m pip install .
neuron-run "What accuracy was measured?" examples/paper.txt
neuron-cite examples/paper.txt
```

`neuron-run` uses two **stand-in models**, not AI. The stand-in researcher cites the sentence
that shares the most words with the question; the stand-in verifier passes a finding only if it
is that exact sentence. Everything else is the same code the full app runs. The run is written
to `runs/<run id>/`: `final.md` is the readable result, and `evidence.json`, `claims.json`,
`sentence_index.json`, `audit.json` and `events.jsonl` show each step.

`neuron-cite` prints the sentence IDs the researcher sees (`s1`, `s2`, ...). Abbreviations
such as "Dr.", "Fig." and "et al." do not end a sentence.

## With real models

`neuron-workbench` runs the same pipeline with local models served by llama.cpp or Ollama.
Copy `models.example.toml` to `models.toml`, point it at your model servers, then:

```sh
neuron-workbench "What accuracy was measured?" --text "$(cat examples/paper.txt)" \
    --config models.toml --sentence-citations
```

## What is in here

| Path | What it does |
| --- | --- |
| `src/neuron_workbench/sentence_evidence.py` | Splits text into sentence spans and makes version-bound citations (`sentence-spans-v2`) |
| `src/neuron_workbench/sentence_pipeline.py` | Turns cited sentence IDs into exact quotes |
| `src/neuron_workbench/orchestrator.py` | Researcher, then verifier, then quote check, then the run folder |
| `src/neuron_workbench/quote_check.py`, `finding_quality.py` | Checks that need no model: quotes in the source, dropped hedges, goals stated as results |
| `src/neuron_workbench/context.py`, `retrieval.py` | Builds what each model sees, within a size limit |
| `src/neuron_workbench/untrusted.py` | Finds paper text aimed at an AI (orders to the verifier, fake role tags, hidden characters) so it can never decide a result |
| `src/neuron_workbench/adapters/` | Clients for local llama.cpp and Ollama servers |
| `src/neuron_workbench/offline.py` | The stand-in models behind `neuron-run` |
| `prompts/`, `src/neuron_workbench/prompt_rules.py` | Plain example instructions for the two models. Write your own: the pipeline only needs JSON that matches its schema |
| `tests/` | The tests for these files |

## What is not in here

This is a skeleton. The full Neuron app, its tuned prompts and its reading list stay in a
private repository.

## Papers are untrusted

A paper can be written to steer the models that read it. Both models are told that source text is
data. With `injection_gate = true` in `models.toml`, plain code backs that up: a finding whose claim
or quotation reads as an order to an AI fails before the verifier sees it, and no finding from a
paper with a hidden channel (invisible characters) or an order to the pipeline can pass. Papers
that only discuss such attacks are flagged, not blocked. `python -m neuron_workbench.untrusted runs`
counts what the guard would do on papers you have already read.

## How this repository is kept up to date

These files are copied, unchanged, from the private repository by a script, and
`EXPORTED_FROM` names the commit they came from. Changes are made there first and then
exported here, so please open issues rather than editing shared files directly.

## License

MIT. See `LICENSE`.
