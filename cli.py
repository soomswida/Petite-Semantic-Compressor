"""Command-line interface for the prompt compression unit."""

from __future__ import annotations

import argparse
import sys

from .compressor import Compressor


def _compressor_from_args(args) -> Compressor:
    raw = getattr(args, "predesignated", "") or ""
    predesignated = [w.strip() for w in raw.split(",") if w.strip()]
    return Compressor(
        predesignated_nouns=predesignated,
        prune_adjectives=not getattr(args, "no_prune", False),
        prune_adverbs=not getattr(args, "no_prune", False),
        keep_negation_adverbs=not getattr(args, "drop_negation_adverbs", False),
        keep_determiners=not getattr(args, "drop_determiners", False),
        encode_logical=not getattr(args, "no_logical", False),
        domain_model=getattr(args, "domain_model", "") or None,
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

    for name in ("compress", "decompress"):
        p = sub.add_parser(name)
        p.add_argument("input", nargs="?", default=None,
                       help="text, a file path, or - for stdin")
        p.add_argument("--file", action="store_true",
                       help="treat INPUT as a file path")
        p.add_argument("--report", action="store_true",
                       help="print compression statistics (compress only)")
        if name == "compress":
            p.add_argument("--predesignated", default="",
                           help="comma-separated noun lemmas never to encode")
            p.add_argument("--no-prune", action="store_true",
                           help="disable adjective/adverb pruning")
            p.add_argument("--no-logical", action="store_true",
                           help="disable logical-symbol encoding")
            p.add_argument("--drop-determiners", action="store_true",
                           help="drop a/an/the")
            p.add_argument("--drop-negation-adverbs", action="store_true",
                           help="erase negation adverbs (not, never, ...)")
            p.add_argument("--domain-model", default="",
                           help="transformers model/path for domain-relevance "
                                "noun classification (e.g. distilbert-base-uncased)")
            p.add_argument("--domain-threshold", type=float, default=0.5,
                           help="relevance probability threshold (default 0.5)")

    args = parser.parse_args(argv)
    text = _read_input(args).strip()

    compressor = _compressor_from_args(args)
    if args.command == "compress":
        result = compressor.compress(text)
        if args.report:
            print(result)
            print("\n--- statistics ---")
            print(compressor.report())
        else:
            print(result)
    else:
        print(compressor.decompress(text))
    return 0


if __name__ == "__main__":
    sys.exit(main())