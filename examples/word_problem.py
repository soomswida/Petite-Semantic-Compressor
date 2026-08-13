"""End-to-end smoke check for word-problem compression.

Runs the flute discount problem (and the function/matrix domain example)
through the compressor and asserts the arithmetic-carrying words survive, so
the core guarantee of the pipeline is verified without a test framework.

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

FUNCTION_MATRIX = (
    "The function returns a matrix while the apples sit in the basket."
)

# Words that must always survive: encoding them destroys the problem.
SURVIVORS = ("discount", "cost", "price", "sale", "%", "15%", "$306")


def build() -> Compressor:
    kwargs: dict = {}
    try:
        from baseline.domain import ZeroShotNLIClassifier  # noqa: F401

        kwargs = {
            "domain_model": "typeform/distilbert-base-uncased-mnli",
            "domain_hypothesis": "mathematics",
        }
    except Exception:
        print("transformers unavailable: running without the NLI layer\n")
    return Compressor(**kwargs)


def assert_survives(out: str, word: str) -> None:
    if word not in out:
        raise SystemExit(
            f"FAIL: arithmetic keyword {word!r} was lost:\n  {out}"
        )


def main() -> int:
    c = build()

    out = c.compress(FLUTE)
    print("compressed  :", out)
    print()
    print(c.report())
    print()

    for word in SURVIVORS:
        assert_survives(out, word)

    if c.domain is not None:
        fx = c.compress(FUNCTION_MATRIX)
        print("compressed  :", fx)
        for word in ("function", "matrix"):
            assert_survives(fx, word)

    print("OK: arithmetic keywords survived compression")
    return 0


if __name__ == "__main__":
    sys.exit(main())
