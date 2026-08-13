"""Regression and API tests for the compression unit.

Run with:  uv run pytest
NLI-mode tests auto-skip when the `domain` extra (transformers) is absent.
"""

from __future__ import annotations

import pytest
from baseline import Compressor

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

# (name, text, survivors, max_ratio or None) -- max_ratio guards the No-NLI
# aggressive pass on entity-rich text; domain-dense examples assert survivors
# only (nothing safe to drop).
CASES = [
    ("flute", FLUTE, ("discount", "cost", "price", "sale", "15%", "$306"), 0.85),
    ("car", CAR, ("speed", "miles", "hour", "far"), None),
    ("perimeter", PERIMETER, ("perimeter", "area", "feet"), 0.85),
    ("train", TRAIN, ("duration", "3:15 pm", "5:45 pm"), 0.85),
    ("bill", BILL, ("bill", "tax", "rate", "$48.50", "8%"), None),
    ("how_many", HOW_MANY, ("How many", "apples", "left"), None),
]


@pytest.fixture(scope="module")
def compressor() -> Compressor:
    return Compressor()


def _has_transformers() -> bool:
    try:
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


requires_nli = pytest.mark.skipif(
    not _has_transformers(), reason="domain extra not installed"
)


@pytest.fixture(scope="module")
def nli_compressor() -> Compressor:
    return Compressor(
        domain_model="typeform/distilbert-base-uncased-mnli",
        domain_hypothesis="mathematics",
    )


@pytest.mark.parametrize("name,text,survivors,max_ratio", CASES)
def test_no_nli_survivors_and_ceiling(compressor, name, text, survivors, max_ratio):
    out = compressor.compress(text)
    ratio = compressor._stats["ratio"]
    for word in survivors:
        assert word in out, f"keyword {word!r} was lost: {out}"
    if max_ratio is not None:
        assert ratio <= max_ratio, f"{name} ratio {ratio:.3f} above ceiling {max_ratio}"


@requires_nli
@pytest.mark.parametrize("name,text,survivors,_max_ratio", CASES)
def test_nli_survivors(nli_compressor, name, text, survivors, _max_ratio):
    out = nli_compressor.compress(text)
    for word in survivors:
        assert word in out, f"keyword {word!r} was lost: {out}"


@requires_nli
def test_nli_domain_nouns_kept(nli_compressor):
    out = nli_compressor.compress(FUNCTION_MATRIX)
    for word in ("function", "matrix"):
        assert word in out, f"domain noun {word!r} was lost: {out}"


def test_reference_example(compressor):
    out = compressor.compress(
        "Alice bought two apples and three pears from Costco, because she "
        "needed them for the recipe."
    )
    assert out == "A bought 2 apples & 3 pears from B, ∵ she needed them for C."


def test_question_measure_adverb_survives(compressor):
    out = compressor.compress(CAR)
    assert "far" in out


def test_interrogative_chunk_kept_verbatim(compressor):
    assert (
        compressor.compress("How many apples are there?")
        == "How many apples are there?"
    )


def test_keep_nouns_extension():
    c = Compressor(keep_nouns=["apple"])
    out = c.compress("The basket of apples was heavy")
    assert "apples" in out


def test_stats_recorded(compressor):
    compressor.compress("The average of 4 numbers is 9. What is their sum?")
    stats = compressor._stats
    for key in ("ratio", "chunks_encoded", "chunks_total", "pruned"):
        assert key in stats


def test_instance_reusable(compressor):
    first = compressor.compress("A plane flies 500 miles in 2 hours.")
    second = compressor.compress("A train leaves at 3:15 pm.")
    assert first and second


def test_cli_compress(capsys):
    from baseline.cli import main

    rc = main(["compress", "first test"])
    assert rc == 0
    assert capsys.readouterr().out.strip() == "1st test"
