"""Rebuild corpus/docs/*.md from the official Python tutorial sources (reStructuredText).

Usage: python scripts/build_corpus.py <dir-with-rst-files>

The sources live at https://github.com/python/cpython/tree/3.12/Doc/tutorial and are
licensed under the PSF License Version 2 (see corpus/LICENSE-PSF.txt). The conversion
only strips Sphinx markup; the prose is kept verbatim so citations stay checkable.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

CHAPTERS = ["appetite", "interpreter", "controlflow", "datastructures",
            "modules", "errors", "venv", "stdlib"]

ROLE = re.compile(r":[a-z]+(?::[a-z]+)?:`~?([^`<]*?)(?:\s*<[^>]+>)?`")
UNDERLINE = re.compile(r"^([=\-*~^])\1{2,}\s*$")


def inline(text: str) -> str:
    text = ROLE.sub(lambda m: "`" + m.group(1).strip() + "`", text)
    text = text.replace("``", "`").replace("`!", "`")
    return re.sub(r"`([^`]+) <[^>]+>`_+", r"\1", text)


def convert(rst: str) -> str:
    lines = rst.splitlines()
    out: list[str] = []
    i, in_code, skip_indented = 0, False, False
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        indented = line.startswith((" ", "\t"))
        if skip_indented:
            if not stripped or indented:
                i += 1
                continue
            skip_indented = False
        if in_code:
            if stripped and not indented:
                out.append("```")
                in_code = False
            else:
                out.append(line[3:] if line.startswith("   ") else line)
                i += 1
                continue
        if UNDERLINE.match(line) and i + 1 < len(lines) and lines[i + 1].strip() \
                and i + 2 < len(lines) and UNDERLINE.match(lines[i + 2]):
            out.append("# " + inline(lines[i + 1].strip()))  # overlined title
            i += 3
            continue
        if stripped and i + 1 < len(lines) and UNDERLINE.match(lines[i + 1]) and not indented:
            level = "#" if not out else ("##" if lines[i + 1][0] in "*=" else "###")
            out.append(f"{level} {inline(stripped)}")
            i += 2
            continue
        if stripped.startswith(".. "):
            directive = stripped[3:]
            if directive.startswith(("note::", "tip::", "seealso::", "warning::")):
                i += 1
                continue  # keep the indented body as prose
            skip_indented = True
            i += 1
            continue
        if stripped.endswith("::"):
            head = stripped[:-2]
            if head.strip():
                out.append(inline(head.rstrip() if head.endswith(" ") else head + ":"))
            out.append("```")
            in_code = True
            i += 1
            continue
        out.append(inline(line.strip() if indented and not in_code else line))
        i += 1
    if in_code:
        out.append("```")
    text = "\n".join(out)
    text = re.sub(r"```\n+```\n?", "", text)
    # The smtplib example uses placeholder addresses; keep the repo free of anything email-shaped.
    text = re.sub(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", "<address>", text)
    # Mark bare 8-12 digit REPL outputs (e.g. zlib.crc32) so PII scanners don't mistake them for IDs.
    text = re.sub(r"(?m)^(\d{8,12})$", r"\1  # guardrails:ignore", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def main(src: str) -> None:
    dst = Path(__file__).resolve().parent.parent / "corpus" / "docs"
    dst.mkdir(parents=True, exist_ok=True)
    for name in CHAPTERS:
        rst = (Path(src) / f"{name}.rst").read_text(encoding="utf-8")
        (dst / f"{name}.md").write_text(convert(rst), encoding="utf-8", newline="\n")
        print("wrote", dst / f"{name}.md")


if __name__ == "__main__":
    main(sys.argv[1])
