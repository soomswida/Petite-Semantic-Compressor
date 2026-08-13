"""End-to-end smoke check for word-problem compression.

Runs a set of word problems through the compressor in both modes and asserts:

  * No NLI (the aggressive policy): arithmetic-carrying words survive AND
    entity-rich examples stay within a max compression ratio (the allowlist
    must not over-keep and silently tank compression).
  * With NLI (if transformers is available): the same survivors plus the
    domain-relevance examples; no ratio ceiling (the NLI deliberately keeps
    more, which is the documented trade-off).

Usage:
    uv run python examples/word_problem.py                    # without NLI
    uv run --extra domain python examples/word_problem.py     # with NLI
"""

from __future__ import annotations

import sys

from baseline.compressor import Compressor

FLUTE = (
    "An instrument store gives a 10% discount to all students off the "
    "original cost of an instrument. During a back to school sale an "
    "additional 15% is taken off the discounted price. Julie, a student at "
    "the local high school, purchases a flute for $306. How much did it "
    "originally cost?"
)

CAR = (
    "A car travels at an average speed of 60 miles per hour for 3 hours. "
    "How far does it travel?"
)

PERIMETER = "The perimeter of a rectangle is 24 feet and its area is 35 square feet."

TRAIN = (
    "A train departs at 3:15 pm and arrives at 5:45 pm. What is the duration "
    "of the trip?"
)

BILL = "The total bill including tax came to $48.50. The tax rate is 8%."

HOW_MANY = "Mary had 5 apples and gave 2 to John. How many apples does she have left?"

FUNCTION_MATRIX = "The function returns a matrix while the apples sit in the basket."

# (name, text, survivors, max_ratio or None)
#
# max_ratio guards the *No NLI* aggressive pass against the allowlist
# over-keeping on entity-rich text (flute, perimeter, train).  Domain-dense
# examples (car, bill, how_many) legitimately compress little or not at all:
# nearly every noun is an arithmetic keyword or a protected question phrase,
# so there is nothing safe to drop -- assert survivors only.
CASES = [
    ("flute", FLUTE, ("discount", "cost", "price", "sale", "15%", "$306"), 0.85),
    ("car", CAR, ("speed", "miles", "hour", "far"), None),
    ("perimeter", PERIMETER, ("perimeter", "area", "feet"), 0.85),
    ("train", TRAIN, ("duration", "3:15 pm", "5:45 pm"), 0.85),
    ("bill", BILL, ("bill", "tax", "rate", "$48.50", "8%"), None),
    ("how_many", HOW_MANY, ("How many", "apples", "left"), None),
]


def build_nli() -> Compressor | None:
    try:
        import transformers  # noqa: F401
    except ImportError:
        # domain extra not installed -- the NLI layer loads transformers
        # lazily, so the constructor alone cannot detect this.
        return None
    return Compressor(
        domain_model="typeform/distilbert-base-uncased-mnli",
        domain_hypothesis="mathematics",
    )


def assert_survives(out: str, word: str) -> None:
    if word not in out:
        raise SystemExit(f"FAIL: keyword {word!r} was lost:\n  {out}")


def main() -> int:
    nli = build_nli()

    print("== No NLI (aggressive) ==")
    c = Compressor()
    for name, text, survivors, max_ratio in CASES:
        out = c.compress(text)
        ratio = c._stats["ratio"]
        print(f"  {name:10} ratio {ratio:.3f} | {out}")
        for word in survivors:
            assert_survives(out, word)
        if max_ratio is not None and ratio > max_ratio:
            raise SystemExit(
                f"FAIL: {name} ratio {ratio:.3f} exceeds ceiling {max_ratio:.3f}"
            )
    print()

    if nli is not None:
        print("== With NLI ==")
        for name, text, survivors, _max_ratio in CASES:
            out = nli.compress(text)
            ratio = nli._stats["ratio"]
            print(f"  {name:10} ratio {ratio:.3f} | {out}")
            for word in survivors:
                assert_survives(out, word)

        fx = nli.compress(FUNCTION_MATRIX)
        print(f"  {'function':10} ratio {nli._stats['ratio']:.3f} | {fx}")
        for word in ("function", "matrix"):
            assert_survives(fx, word)
        print()

    print("OK: arithmetic keywords survived; No-NLI entity-rich ratios within ceiling")
    return 0


if __name__ == "__main__":
    sys.exit(main())
