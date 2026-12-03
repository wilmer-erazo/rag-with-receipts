"""Pluggable answer generators. Every provider returns claims with receipts, or abstains.

- `fake` (default): deterministic and extractive. No network, no key. Used in CI.
- `anthropic`: calls the Messages API with the key from ANTHROPIC_API_KEY (never stored).
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence

from .retrieval import Hit
from .text import content_terms, prose_sentences
from .verify import Claim

DEFAULT_MODEL = "claude-haiku-5-5"


@dataclass
class Draft:
    claims: list[Claim] = field(default_factory=list)
    abstained: bool = False
    reason: str = ""


class Provider(Protocol):
    name: str

    def draft(self, question: str, hits: Sequence[Hit]) -> Draft: ...


class FakeProvider:
    """Picks the sentences that best overlap the question from the top chunks.

    It quotes them verbatim, so it is a lower bound on what a real model can do,
    and it makes the whole pipeline reproducible byte-for-byte.
    """

    name = "fake"

    def __init__(self, max_claims: int = 2, min_overlap: float = 0.5):
        self.max_claims, self.min_overlap = max_claims, min_overlap

    def draft(self, question: str, hits: Sequence[Hit]) -> Draft:
        terms = set(content_terms(question))
        scored = []
        for rank, hit in enumerate(hits[:3]):
            for sentence in prose_sentences(hit.chunk.text):
                overlap = len(terms & set(content_terms(sentence))) / max(len(terms), 1)
                if overlap >= self.min_overlap:
                    scored.append((-overlap, rank, sentence, hit.chunk.id))
        scored.sort(key=lambda s: s[:2])
        claims, used = [], set()
        for _, _, sentence, chunk_id in scored:
            if sentence not in used:
                used.add(sentence)
                claims.append(Claim(sentence, chunk_id, sentence))
            if len(claims) == self.max_claims:
                break
        if not claims:
            return Draft(abstained=True, reason="no sentence in the evidence matches the question")
        return Draft(claims)


PROMPT = """Answer the question using ONLY the sources below.
Return JSON and nothing else, in one of these two shapes:
{{"claims": [{{"text": "<one sentence>", "chunk_id": "<id>", "quote": "<exact span copied from that source>"}}]}}
{{"abstain": true, "reason": "<why the sources are not enough>"}}
Rules: every claim needs a quote copied character-for-character from the cited source.
If the sources do not answer the question, abstain. Do not use outside knowledge.

Question: {question}

Sources:
{sources}"""

Transport = Callable[[dict, dict], dict]


def _http(payload: dict, headers: dict) -> dict:  # pragma: no cover - real network
    req = urllib.request.Request("https://api.anthropic.com/v1/messages",
                                 data=json.dumps(payload).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str | None = None, transport: Transport = _http):
        self.model = model or os.environ.get("RAG_MODEL", DEFAULT_MODEL)
        self.transport = transport

    def draft(self, question: str, hits: Sequence[Hit]) -> Draft:
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set; use --provider fake to run offline")
        sources = "\n\n".join(f"[{h.chunk.id}]\n{h.chunk.text}" for h in hits)
        payload = {"model": self.model, "max_tokens": 800,
                   "messages": [{"role": "user", "content": PROMPT.format(question=question, sources=sources)}]}
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        body = self.transport(payload, headers)
        text = "".join(b.get("text", "") for b in body.get("content", []) if b.get("type") == "text")
        return parse_draft(text)


def parse_draft(text: str) -> Draft:
    """Parse model JSON defensively; anything malformed becomes an abstention, not a crash."""
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start : end + 1])
    except ValueError:
        return Draft(abstained=True, reason="model output was not valid JSON")
    if data.get("abstain"):
        return Draft(abstained=True, reason=str(data.get("reason", "model abstained")))
    claims = [Claim(str(c.get("text", "")), str(c.get("chunk_id", "")), str(c.get("quote", "")))
              for c in data.get("claims", []) if isinstance(c, dict)]
    return Draft(claims) if claims else Draft(abstained=True, reason="model returned no claims")


def get_provider(name: str | None = None) -> Provider:
    name = name or os.environ.get("RAG_PROVIDER", "fake")
    if name == "fake":
        return FakeProvider()
    if name == "anthropic":
        return AnthropicProvider()
    raise ValueError(f"unknown provider {name!r} (expected 'fake' or 'anthropic')")
