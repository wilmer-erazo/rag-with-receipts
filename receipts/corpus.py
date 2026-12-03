"""Load Markdown documents and split them into citable chunks with stable ids."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CORPUS = Path(__file__).resolve().parent.parent / "corpus" / "docs"
MAX_CHARS = 1600


@dataclass(frozen=True)
class Chunk:
    id: str        # e.g. "errors:handling-exceptions-2"
    doc: str       # file stem, e.g. "errors"
    section: str   # heading text
    text: str


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower().replace("`", "")).strip("-") or "intro"


def _sections(markdown: str) -> list[tuple[str, str]]:
    """Split on ## / ### headings that are outside code fences."""
    sections: list[tuple[str, list[str]]] = [("intro", [])]
    in_code = False
    for line in markdown.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        heading = re.match(r"^#{1,3} (.+)$", line)
        if heading and not in_code:
            sections.append((heading.group(1).strip(), []))
        else:
            sections[-1][1].append(line)
    return [(title, "\n".join(body).strip()) for title, body in sections if "\n".join(body).strip()]


def _windows(body: str) -> list[str]:
    """Pack paragraphs (never splitting inside a code fence) into windows of ~MAX_CHARS."""
    blocks, current, in_code = [], [], False
    for line in body.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        if not line.strip() and not in_code and current:
            blocks.append("\n".join(current))
            current = []
        elif line.strip() or in_code:
            current.append(line)
    if current:
        blocks.append("\n".join(current))
    windows, buf = [], ""
    for block in blocks:
        if buf and len(buf) + len(block) > MAX_CHARS:
            windows.append(buf)
            buf = ""
        buf = f"{buf}\n\n{block}" if buf else block
    if buf:
        windows.append(buf)
    return windows


def load_corpus(directory: Path | str = DEFAULT_CORPUS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(directory).glob("*.md")):
        doc = path.stem
        for title, body in _sections(path.read_text(encoding="utf-8")):
            parts = _windows(body)
            for n, part in enumerate(parts, start=1):
                suffix = f"-{n}" if len(parts) > 1 else ""
                chunks.append(Chunk(f"{doc}:{slug(title)}{suffix}", doc, title, part))
    ids = [c.id for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate chunk ids in corpus")
    return chunks
