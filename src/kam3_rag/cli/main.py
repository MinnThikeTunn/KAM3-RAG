"""Top-level `kam3-rag` CLI entrypoint."""

from __future__ import annotations

import argparse
import sys

from kam3_rag import __version__
from kam3_rag.cli import check, demo, report, run, setup, updates


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kam3-rag",
        description="KAM³-RAG: Knowledge Allocation and Memory Coordination for RAG",
    )
    parser.add_argument("--version", action="version", version=f"kam3-rag {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    setup.register(sub)
    check.register(sub)
    demo.register(sub)
    run.register(sub)
    updates.register(sub)
    report.register(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
