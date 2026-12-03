"""CLI: `python -m receipts ask "question"` and `python -m receipts eval --gate`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .evaluate import main as eval_main
from .llm import get_provider
from .pipeline import RAG


def cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="receipts", description="RAG that answers with receipts or not at all.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    ask = sub.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--provider", choices=["fake", "anthropic"])
    ask.add_argument("--json", action="store_true", help="print the full answer as JSON")
    ev = sub.add_parser("eval", help="run the eval set and write reports/")
    ev.add_argument("--provider", choices=["fake", "anthropic"])
    ev.add_argument("--out", type=Path, default=Path("reports"))
    ev.add_argument("--gate", action="store_true", help="exit 1 if any metric misses its threshold")
    args = parser.parse_args(argv)

    if args.cmd == "eval":
        return eval_main(args.out, args.gate, args.provider)
    answer = RAG(provider=get_provider(args.provider)).ask(args.question)
    print(json.dumps(answer.to_dict(), indent=2) if args.json else answer.render())
    return 0


if __name__ == "__main__":
    sys.exit(cli())
