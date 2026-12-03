"""Deterministic receipt verifier. No model is asked whether a citation is right.

A claim survives only if:
  1. it cites a chunk that was actually retrieved for this question,
  2. its quote appears *literally* in that chunk (whitespace and curly quotes normalized),
  3. the quote is long enough to mean something, and
  4. the claim's content words are (mostly) present in the quote: lexical support.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .corpus import Chunk
from .text import collapse, content_terms

MIN_QUOTE_WORDS = 5
MIN_SUPPORT = 0.6


@dataclass(frozen=True)
class Claim:
    text: str       # the sentence shown to the user
    chunk_id: str   # which chunk it rests on
    quote: str      # verbatim span from that chunk


@dataclass(frozen=True)
class Verdict:
    claim: Claim
    ok: bool
    reason: str


def support(claim_text: str, quote: str) -> float:
    """Share of the claim's content terms that also occur in the quote."""
    claim_terms = content_terms(claim_text)
    if not claim_terms:
        return 0.0
    quote_terms = set(content_terms(quote))
    return sum(t in quote_terms for t in claim_terms) / len(claim_terms)


def verify_claim(claim: Claim, retrieved: Mapping[str, Chunk]) -> Verdict:
    chunk = retrieved.get(claim.chunk_id)
    if chunk is None:
        return Verdict(claim, False, f"cites {claim.chunk_id!r}, which was not retrieved")
    quote = collapse(claim.quote)
    if len(quote.split()) < MIN_QUOTE_WORDS:
        return Verdict(claim, False, "quote too short to be evidence")
    if quote not in collapse(chunk.text):
        return Verdict(claim, False, "quote not found verbatim in source")
    if support(claim.text, quote) < MIN_SUPPORT:
        return Verdict(claim, False, "claim says more than its quote")
    return Verdict(claim, True, "ok")


def verify(claims: list[Claim], retrieved: Mapping[str, Chunk]) -> list[Verdict]:
    return [verify_claim(c, retrieved) for c in claims]
