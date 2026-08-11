"""Command-line interface for the prompt compression unit."""

from __future__ import annotations

import argparse
import sys

from .compressor import Compressor


def _compressor_from_args(args) -> Compressor:
    predesignated = (
        [w.strip() for w in args.predesignated.split(",") if w.strip()]
        if args.predesignated
        else ()
    )
    return Compressor(
        predesignated_nouns=predesignated,
        prune_adjectives=not args.no_prune,
        prune_adverbs=not args.no_prune,
        keep_negation_adverbs=not args.drop_negation_adverbs,
        keep_determiners=not args.drop_determiners,
        encode_logical=not args.no_logical,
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