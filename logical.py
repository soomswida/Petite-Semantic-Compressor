"""Logical-symbol encoding: number words, conjunctions, and simple operators.

This layer implements rule (2) of specification.md.  Words that stand for
numbers ("two thousand") are turned into digits, and common logical connectors
("and", "because", ...) are turned into symbols.  The mappings are kept
deliberately conservative so that the compressed output stays readable.
"""

from __future__ import annotations

_UNITS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_SCALES = {
    "hundred": 100,
    "thousand": 1000,
    "million": 10**6,
    "billion": 10**9,
    "trillion": 10**12,
}

_ORDINALS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
    "thirteenth": 13,
    "fourteenth": 14,
    "fifteenth": 15,
    "sixteenth": 16,
    "seventeenth": 17,
    "eighteenth": 18,
    "nineteenth": 19,
    "twentieth": 20,
    "thirtieth": 30,
    "fortieth": 40,
    "fiftieth": 50,
    "sixtieth": 60,
    "seventieth": 70,
    "eightieth": 80,
    "ninetieth": 90,
}

_NUM_WORDS = {**_UNITS, **_TENS, **_SCALES, **_ORDINALS}

# Nouns (lemmas) that carry the arithmetic structure of a word problem.  They
# always survive compression verbatim: encoding "discount" or "cost" to a
# letter destroys the problem.  The domain/NLI layer never judges these; they
# are a deterministic allowlist grouped by word-problem family (money,
# quantity/measurement, geometry).  Keep it curated -- a word-identity list
# cannot see context, so entry cost is "always kept, even off-domain".
ARITHMETIC_KEYWORDS = {
    # money / pricing
    "discount",
    "cost",
    "price",
    "percent",
    "sale",
    "amount",
    "total",
    "rate",
    "tax",
    "interest",
    "value",
    "bill",
    "charge",
    "fare",
    "fee",
    "profit",
    "loss",
    "revenue",
    "wage",
    "salary",
    "refund",
    # quantity / measurement / arithmetic relations
    "length",
    "width",
    "height",
    "depth",
    "distance",
    "perimeter",
    "area",
    "volume",
    "capacity",
    "weight",
    "mass",
    "speed",
    "velocity",
    "duration",
    "average",
    "ratio",
    "fraction",
    "sum",
    "difference",
    "product",
    "quotient",
    "remainder",
    # geometry -- measured quantities, not shape labels (a shape like
    # "rectangle" is recoverable from context and stays encodable)
    "radius",
    "diameter",
    "circumference",
    "angle",
}

# Logical connectors / operators -> symbols.  Configurable, not exhaustive.
LOGICAL_MAP = {
    "and": "&",
    "or": "|",
    "versus": "vs",
    "because": "∵",
    "therefore": "∴",
    "percent": "%",
    "plus": "+",
    "minus": "-",
    "times": "x",
    "equals": "=",
}

# Operators are only rewritten when they sit next to a number, so that "times
# of our lives" is not turned into "x of our lives".
OPERATORS = {"plus", "minus", "times", "equals"}

# Adverbs that must survive the "erase all adverbs" rule.
NEGATION_ADVERBS = {
    "not",
    "never",
    "no",
    "nor",
    "none",
    "nothing",
    "n't",
    "nowhere",
    "neither",
}

_ORDINAL_SUFFIX = {1: "st", 2: "nd", 3: "rd"}


def _ordinal_suffix(value: int) -> str:
    if 10 <= value % 100 <= 20:
        return "th"
    return _ORDINAL_SUFFIX.get(value % 10, "th")


def is_number_word(word: str) -> bool:
    """True if `word` is a number word, incl. hyphenated forms (twenty-one)."""
    w = word.strip().lower()
    if w in _NUM_WORDS:
        return True
    if "-" in w:
        parts = w.split("-")
        return len(parts) == 2 and all(p in _UNITS or p in _TENS for p in parts)
    return False


def _parse_phrase(words: list[str]) -> int | None:
    """Turn a run of number words into an integer, or None if invalid."""
    total = 0
    current = 0
    for w in words:
        w = w.strip().lower()
        if w == "and":
            continue
        if "-" in w:
            a, b = w.split("-")
            current += _TENS.get(a, 0) + _UNITS.get(b, 0)
            continue
        if w in _SCALES:
            current = (current or 1) * _SCALES[w]
            total += current
            current = 0
        elif w in _TENS:
            current += _TENS[w]
        elif w in _ORDINALS:
            current += _ORDINALS[w]
        elif w in _UNITS:
            current += _UNITS[w]
        else:
            return None
    return total + current


def number_run_value(words: list[str]) -> str | None:
    """Render a run of number words as digits ("two" -> "2", "first" -> "1st")."""
    if not words:
        return None
    last = words[-1].strip().lower()
    is_ordinal = last in _ORDINALS
    value = _parse_phrase(words)
    if value is None:
        return None
    if is_ordinal:
        return f"{value}{_ordinal_suffix(value)}"
    return str(value)
