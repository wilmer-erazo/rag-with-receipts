"""Tokenization, light stemming and sentence splitting shared by retrieval and verification."""

from __future__ import annotations

import re

STOPWORDS = frozenset("""
a about above after again all also am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from
further had has have having he her here hers him his how i if in into is it its itself
just me more most my no nor not now of off on once only or other our out over own same
she should so some such than that the their them then there these they this those
through to too under until up very was we were what when where which while who whom
why will with would you your python use using used way get
write many according difference look need want work mean happen explain tell show
make find best good kind thing
""".split())  # last two lines: question-intent words that say nothing about the topic

WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z`*\"(])")


def stem(word: str) -> str:
    """A deliberately tiny suffix stripper: good enough to match 'lists'/'list', 'raised'/'raise'."""
    for suffix in ("ingly", "ing", "ies", "es", "ed", "ly", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            word = word[: -len(suffix)] + ("y" if suffix == "ies" else "")
            break
    return word[:-1] if len(word) > 4 and word.endswith("e") else word


def tokens(text: str) -> list[str]:
    """Lowercased, stemmed word tokens (stopwords kept, used for BM25 and n-gram search)."""
    return [stem(w.lower()) for w in WORD.findall(text)]


def content_terms(text: str) -> list[str]:
    """Distinct stemmed tokens that carry meaning (stopwords removed), in order of appearance."""
    seen: dict[str, None] = {}
    for w in WORD.findall(text):
        low = w.lower()
        if low not in STOPWORDS and len(low) > 1:
            seen.setdefault(stem(low), None)
    return list(seen)


def collapse(text: str) -> str:
    """Normalize whitespace and typographic quotes only; everything else must match exactly."""
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    return " ".join(text.split())


def prose_sentences(text: str) -> list[str]:
    """Sentences outside fenced code blocks, whitespace-collapsed."""
    prose, in_code = [], False
    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
            prose.append("\n")
            continue
        if not in_code and not line.startswith("#"):
            prose.append(line)
    paragraphs = re.split(r"\n\s*\n", "\n".join(prose))
    out = []
    for para in paragraphs:
        flat = collapse(para)
        out.extend(s for s in SENTENCE_END.split(flat) if len(s.split()) >= 5)
    return out
