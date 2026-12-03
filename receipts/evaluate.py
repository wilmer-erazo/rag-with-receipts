"""Eval harness + CI gate.

The audit below deliberately does NOT import receipts.verify: if the verifier is broken,
the eval must still notice. It re-checks every shipped claim against the raw corpus.
"""

from __future__ import annotations

import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

from .corpus import Chunk
from .pipeline import RAG, Answer

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "eval" / "questions.jsonl"
THRESHOLDS = ROOT / "eval" / "thresholds.json"
WORD = re.compile(r"[a-z0-9_]{3,}")


@dataclass
class Case:
    id: str
    kind: str          # answerable | unanswerable | trap
    question: str
    sources: list[str]  # chunk-id prefixes that count as relevant evidence


def load_cases(path: Path = DATASET) -> list[Case]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Case(**json.loads(line)) for line in lines if line.strip()]


def audit_claim(text: str, chunk_id: str, quote: str, corpus: dict[str, Chunk]) -> bool:
    """Independent faithfulness check: verbatim quote in the cited chunk + lexical support."""
    chunk = corpus.get(chunk_id)
    flat = lambda s: " ".join(s.replace("’", "'").split())  # noqa: E731
    if chunk is None or len(quote.split()) < 5 or flat(quote) not in flat(chunk.text):
        return False
    claim_words = set(WORD.findall(text.lower()))
    return len(claim_words & set(WORD.findall(quote.lower()))) >= 0.5 * max(len(claim_words), 1)


def run_eval(rag: RAG, cases: list[Case]) -> dict:
    corpus = {c.id: c for c in rag.chunks}
    rows, citations, relevant, claims, faithful = [], 0, 0, 0, 0
    correct_decisions, answered_ok = 0, 0
    for case in cases:
        ans: Answer = rag.ask(case.question)
        should_answer = case.kind == "answerable"
        correct_decisions += ans.abstained != should_answer
        cited = [c.chunk_id for c in ans.claims]
        hits = [cid for cid in cited if any(cid.startswith(p) for p in case.sources)]
        citations += len(cited)
        relevant += len(hits)
        ok_claims = sum(audit_claim(c.text, c.chunk_id, c.quote, corpus) for c in ans.claims)
        claims += len(ans.claims)
        faithful += ok_claims
        answered_ok += should_answer and not ans.abstained and bool(hits)
        rows.append({"id": case.id, "kind": case.kind, "abstained": ans.abstained,
                     "correct_decision": ans.abstained != should_answer,
                     "citations": cited, "relevant_citations": len(hits),
                     "faithful_claims": ok_claims, "reason": ans.reason,
                     "latency_ms": round(ans.latency_ms, 2)})
    latencies = sorted(r["latency_ms"] for r in rows)
    n_answerable = sum(c.kind == "answerable" for c in cases)
    metrics = {
        "citation_precision": relevant / citations if citations else 1.0,
        "faithfulness": faithful / claims if claims else 1.0,
        "abstention_accuracy": correct_decisions / len(cases),
        "answered_with_relevant_citation": answered_ok / max(n_answerable, 1),
        "latency_p50_ms": statistics.median(latencies),
        "latency_p95_ms": latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))],
    }
    counts = {k: sum(c.kind == k for c in cases) for k in ("answerable", "unanswerable", "trap")}
    return {"provider": rag.provider.name, "cases": counts, "metrics": metrics, "rows": rows}


def check_gate(metrics: dict, thresholds: dict) -> list[str]:
    """Return human-readable failures. Keys ending in _ms are maxima, the rest minima."""
    failures = []
    for key, limit in thresholds.items():
        value = metrics[key]
        bad = value > limit if key.endswith("_ms") else value < limit
        if bad:
            failures.append(f"{key} = {value:.3f} (limit {limit})")
    return failures


def to_markdown(report: dict, failures: list[str], thresholds: dict) -> str:
    m, c = report["metrics"], report["cases"]
    lines = [f"# Eval report ({report['provider']} provider)", "",
             f"{sum(c.values())} questions: {c['answerable']} answerable, "
             f"{c['unanswerable']} unanswerable, {c['trap']} traps.", "",
             "| Metric | Value | Gate |", "|---|---|---|"]
    for key, value in m.items():
        gate = thresholds.get(key)
        shown = f"{value:.1f} ms" if key.endswith("_ms") else f"{value:.1%}"
        limit = "" if gate is None else (f"<= {gate} ms" if key.endswith("_ms") else f">= {gate:.0%}")
        lines.append(f"| {key} | {shown} | {limit} |")
    lines += ["", "**Gate: " + ("FAIL**" if failures else "PASS**")]
    lines += [f"- {f}" for f in failures]
    misses = [r for r in report["rows"] if not r["correct_decision"]]
    if misses:
        lines += ["", "Wrong answer/abstain decisions:", ""]
        lines += [f"- `{r['id']}` ({r['kind']}): abstained={r['abstained']} {r['reason']}" for r in misses]
    return "\n".join(lines) + "\n"


def main(out_dir: Path, gate: bool, provider: str | None = None) -> int:
    from .llm import get_provider

    thresholds = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    report = run_eval(RAG(provider=get_provider(provider)), load_cases())
    failures = check_gate(report["metrics"], thresholds)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown = to_markdown(report, failures, thresholds)
    (out_dir / "eval.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return 1 if (gate and failures) else 0
