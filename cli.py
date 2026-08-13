"""Command-line interface for the prompt compression unit."""

from __future__ import annotations

import argparse
import sys

from .compressor import Compressor


def _compressor_from_args(args) -> Compressor:
    keep_raw = getattr(args, "keep_nouns", "") or ""
    keep_nouns = [w.strip() for w in keep_raw.split(",") if w.strip()]
    return Compressor(
        keep_nouns=keep_nouns,
        domain_model=getattr(args, "domain_model", "") or None,
        domain_hypothesis=getattr(args, "domain_hypothesis", "") or None,
        domain_threshold=getattr(args, "domain_threshold", 0.5),
    )


def _read_input(args) -> str:
    if args.input is None or args.input == "-":
        return sys.stdin.read()
    if args.file:
        with open(args.input, encoding="utf-8") as fh:
            return fh.read()
    return args.input


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="prompt-compressor",
        description="Grammar-aware semantic compression unit (spaCy).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("compress")
    p.add_argument("input", nargs="?", default=None,
                   help="text, a file path, or - for stdin")
    p.add_argument("--file", action="store_true",
                   help="treat INPUT as a file path")
    p.add_argument("--report", action="store_true",
                   help="print compression statistics")
    p.add_argument("--keep-nouns", default="",
                   help="comma-separated lemmas to add to the arithmetic "
                        "keep-allowlist (never encoded)")
    p.add_argument("--domain-model", default="",
                   help="MNLI checkpoint for zero-shot relevance "
                        "(default typeform/distilbert-base-uncased-mnli)")
    p.add_argument("--domain-hypothesis", default="",
                   help="domain description for the relevance hypothesis, "
                        "e.g. 'mathematics and programming' (required with "
                        "--domain-model)")
    p.add_argument("--domain-threshold", type=float, default=0.5,
                   help="entailment probability threshold (default 0.5)")

    args = parser.parse_args(argv)
    if args.domain_model and not args.domain_hypothesis:
        parser.error("--domain-model requires --domain-hypothesis, "
                     "e.g. --domain-hypothesis mathematics")
    text = _read_input(args).strip()

    compressor = _compressor_from_args(args)
    result = compressor.compress(text)
    if args.report:
        print(result)
        print("\n--- statistics ---")
        print(compressor.report())
    else:
        print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())