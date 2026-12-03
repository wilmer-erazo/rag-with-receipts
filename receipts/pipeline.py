"""retrieve -> evidence gate -> draft -> verify -> answer (or abstain)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from . import verify as verifier
from .corpus import Chunk, load_corpus
from .llm import Provider, get_provider
from .retrieval import Hit, HybridRetriever
from .text import content_terms

ABSTAIN_TEXT = "I don't have evidence for that in the corpus."


@dataclass
class Config:
    top_k: int = 5
    min_bm25: float = 5.0       # best lexical score must clear this
    min_coverage: float = 0.8  # share of question terms found in one retrieved chunk


@dataclass
class Answer:
    question: str
    claims: list[verifier.Claim] = field(default_factory=list)
    rejected: list[verifier.Verdict] = field(default_factory=list)
    abstained: bool = False
    reason: str = ""
    hits: list[Hit] = field(default_factory=list)
    latency_ms: float = 0.0

    def render(self) -> str:
        if self.abstained:
            return f"{ABSTAIN_TEXT}\n  reason: {self.reason}"
        lines = [f"{c.text} [{c.chunk_id}]" for c in self.claims]
        lines.append("\nReceipts:")
        lines += [f"  [{c.chunk_id}] \"{c.quote}\"  (verified)" for c in self.claims]
        if self.rejected:
            lines += [f"  dropped: [{v.claim.chunk_id}] {v.reason}" for v in self.rejected]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "question": self.question, "abstained": self.abstained, "reason": self.reason,
            "claims": [vars(c) for c in self.claims],
            "rejected": [{"chunk_id": v.claim.chunk_id, "reason": v.reason} for v in self.rejected],
            "retrieved": [h.chunk.id for h in self.hits], "latency_ms": round(self.latency_ms, 2),
        }


def coverage(question: str, chunk: Chunk) -> float:
    terms = content_terms(question)
    if not terms:
        return 0.0
    present = set(content_terms(f"{chunk.section} {chunk.text}"))
    return sum(t in present for t in terms) / len(terms)


class RAG:
    def __init__(self, chunks: list[Chunk] | None = None, provider: Provider | None = None,
                 config: Config | None = None):
        self.chunks = chunks if chunks is not None else load_corpus()
        self.retriever = HybridRetriever(self.chunks)
        self.provider = provider or get_provider()
        self.config = config or Config()

    def evidence_gate(self, question: str, hits: list[Hit]) -> str | None:
        """Return a reason to abstain before calling the model, or None if evidence is enough."""
        if not hits or max(h.bm25 for h in hits) < self.config.min_bm25:
            return "retrieval scores below threshold"
        best = max(coverage(question, h.chunk) for h in hits)
        if best < self.config.min_coverage:
            return f"best chunk covers only {best:.0%} of the question's terms"
        return None

    def ask(self, question: str) -> Answer:
        start = time.perf_counter()
        hits = self.retriever.search(question, self.config.top_k)
        answer = Answer(question, hits=hits)
        reason = self.evidence_gate(question, hits)
        if reason is None:
            draft = self.provider.draft(question, hits)
            if draft.abstained:
                reason = draft.reason
            else:
                verdicts = verifier.verify(draft.claims, {h.chunk.id: h.chunk for h in hits})
                answer.claims = [v.claim for v in verdicts if v.ok]
                answer.rejected = [v for v in verdicts if not v.ok]
                if not answer.claims:
                    reason = "no claim survived verification"
        if reason:
            answer.abstained, answer.reason, answer.claims = True, reason, []
        answer.latency_ms = (time.perf_counter() - start) * 1000
        return answer
