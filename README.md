# rag-with-receipts

[![ci](https://github.com/wilmer-erazo/rag-with-receipts/actions/workflows/ci.yml/badge.svg)](https://github.com/wilmer-erazo/rag-with-receipts/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![deps](https://img.shields.io/badge/runtime%20deps-0-brightgreen)
![license](https://img.shields.io/badge/license-MIT-lightgrey)

**A retrieval-augmented QA system that answers only with citations it can prove, says "I don't have evidence" when it can't, and fails CI when its own eval regresses.**

## The problem

Most RAG demos show a fluent answer with a list of "sources" underneath. Nobody checks whether the
sources actually contain what the answer says. In production that turns into confident answers
with decorative citations, and a team that only finds out from users.

This project treats every sentence as a claim that needs a receipt:

- each sentence carries the **chunk id** it rests on and the **exact text** it quotes;
- a **deterministic verifier** (no LLM-as-judge) checks that the quote exists verbatim in a chunk that was really retrieved, and that the sentence doesn't say more than the quote;
- if the evidence is too weak, the system **abstains** instead of guessing;
- an **eval harness** measures all of this on 42 questions and is wired into GitHub Actions as a **gate**: if a metric drops below its threshold, the build goes red. A test breaks the verifier on purpose to prove the gate fires.

## Demo (real output, default offline mode)

```console
$ python -m receipts ask "When does the finally clause execute?"
If a `finally` clause is present, the `finally` clause will execute as the last task before the `try` statement completes. [errors:defining-clean-up-actions-1]
If the exception is not handled by an `except` clause, the exception is re-raised after the `finally` clause has been executed. [errors:defining-clean-up-actions-1]

Receipts:
  [errors:defining-clean-up-actions-1] "If a `finally` clause is present, the `finally` clause will execute as the last task before the `try` statement completes."  (verified)
  [errors:defining-clean-up-actions-1] "If the exception is not handled by an `except` clause, the exception is re-raised after the `finally` clause has been executed."  (verified)

$ python -m receipts ask "How do I read a CSV file with pandas?"
I don't have evidence for that in the corpus.
  reason: best chunk covers only 75% of the question's terms

$ python -m receipts ask "What is the capital of France?"
I don't have evidence for that in the corpus.
  reason: retrieval scores below threshold
```

The pandas question is a *trap*: it is close to the corpus ("read", "file", "CSV" all appear in the
Python tutorial) but the corpus never mentions pandas. A naive RAG would happily answer it.

`python -m receipts ask "..." --json` prints the full answer object, including retrieved chunk ids,
dropped claims and latency.

## Quickstart

```bash
git clone https://github.com/wilmer-erazo/rag-with-receipts && cd rag-with-receipts
python -m receipts ask "How can I use a list as a queue efficiently?"   # no install, no network, no key
python -m unittest discover -s tests -t .                              # 22 tests
python -m receipts eval --gate                                         # writes reports/eval.md + eval.json
```

Optional extras:

| What | How |
|---|---|
| Real LLM (Anthropic) | `export ANTHROPIC_API_KEY=...` then `--provider anthropic` (default model `claude-haiku-5-5`, override with `RAG_MODEL`) |
| Real embeddings | `pip install ".[embeddings]"` then `RAG_EMBEDDINGS=minilm` |

The key is read from the environment at call time and never written anywhere.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> R
    subgraph R[Hybrid retrieval]
        B[BM25<br/>hand-written] --> F[Reciprocal<br/>Rank Fusion]
        D[char n-gram TF-IDF<br/>or MiniLM embeddings] --> F
    end
    F --> G{Evidence gate<br/>BM25 score + term coverage}
    G -- too weak --> A["Abstain: I don't have evidence"]
    G -- enough --> P[Provider<br/>fake / anthropic]
    P -- claims + quotes --> V{Deterministic verifier<br/>retrieved? verbatim?<br/>supported?}
    V -- all rejected --> A
    V -- verified claims --> OUT[Answer with receipts]
    OUT -.-> E[Eval harness<br/>independent audit]
    E -.-> CI[GitHub Actions gate]
```

| Module | Role |
|---|---|
| `receipts/corpus.py` | Splits Markdown by heading into ~1.6k-char chunks with stable ids like `errors:raising-exceptions` |
| `receipts/retrieval.py` | BM25 from scratch, offline char-4-gram TF-IDF, optional MiniLM; fused with RRF |
| `receipts/pipeline.py` | Evidence gate, provider call, verification, abstention |
| `receipts/verify.py` | The verifier: retrieved chunk, verbatim quote (whitespace-normalized), min quote length, lexical support |
| `receipts/llm.py` | `fake` deterministic extractive provider; `anthropic` provider over plain HTTPS (no SDK); malformed model JSON becomes an abstention, not a crash |
| `receipts/evaluate.py` | Metrics, Markdown/JSON report, gate. Its audit does **not** import the verifier, so a broken verifier can't grade itself |

## Eval results

42 hand-written questions over the corpus (`eval/questions.jsonl`): 26 answerable, 8 off-topic, and
8 traps that sit right next to the corpus (conda, pandas, asyncio, threading, multiple inheritance,
the GIL...). Fake provider, from `python -m receipts eval --gate`:

| Metric | Value | Gate |
|---|---|---|
| citation precision (citations pointing to a gold section) | 93.5% | >= 85% |
| faithfulness (claims whose quote is verbatim in the cited chunk and supports the sentence) | 100.0% | >= 100% |
| abstention accuracy (answered when it should, abstained when it should) | 97.6% | >= 90% |
| answerable questions answered with a relevant citation | 92.3% | >= 85% |
| latency p50 / p95 | 7.5 ms / 12.6 ms | p95 <= 250 ms |

The misses are kept, not tuned away:

- `a23` "How do I list the names a module defines?" abstains: retrieval puts the wrong section first, so the gate refuses. Abstaining beats citing the wrong page, but it is still a miss.
- `a20` "Where does the interpreter look for a module when it is imported?" answers with true, verified quotes from the wrong section (`modules:more-on-modules-2`). This is the honest lesson of the project: **verified is not the same as relevant**. The verifier guarantees the quote is real; only the eval's citation-precision metric catches that it doesn't answer the question.

### Proving the gate fires

`tests/test_gate.py` breaks the verifier on purpose:

| Scenario | Result |
|---|---|
| Healthy verifier + a "sloppy" model that appends a made-up claim to every answer | gate **passes**: the verifier drops every fabricated claim |
| Verifier patched to accept everything + the same sloppy model | gate **fails** on `faithfulness` |
| Verifier patched to reject everything | gate **fails** on `abstention_accuracy` |
| `receipts eval --gate` with a broken verifier | exits with code `1`, report says `Gate: FAIL` |

## Limitations

- **Thresholds were calibrated on the same 42 questions they gate.** There is no held-out set, so the numbers above are optimistic. A held-out split is the first thing to add.
- **The fake provider is extractive.** It copies sentences, so 100% faithfulness is expected for it. The interesting run is `--provider anthropic`, which is wired and unit-tested against a stub transport but not run in CI (no key in CI by design).
- **"Faithfulness" here is lexical, not entailment.** A sentence passes if its content words appear in a verbatim quote. A paraphrase with synonyms can be rejected; a negation flip with the same words could pass. It is a cheap, deterministic floor, not a semantic judge.
- **The evidence gate is lexical too.** Term coverage catches traps like "pandas" or "conda", but questions phrased with words the corpus never uses will abstain. Real embeddings (`RAG_EMBEDDINGS=minilm`) help retrieval; the gate itself is still term-based.
- Small, English-only corpus (8 chapters, ~118 chunks). BM25 and n-gram scoring are brute force; fine at this size, not at a million chunks.

## Corpus and license

The corpus is 8 chapters of the official [Python Tutorial](https://docs.python.org/3.12/tutorial/),
converted from reStructuredText by `scripts/build_corpus.py`.
Copyright (c) 2001-2023 Python Software Foundation; All Rights Reserved. Used under the
PSF License Version 2; the full notice and a summary of changes are in
[`corpus/LICENSE-PSF.txt`](corpus/LICENSE-PSF.txt).

The code is MIT licensed, see [`LICENSE`](LICENSE).
