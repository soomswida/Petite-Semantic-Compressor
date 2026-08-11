"""Pseudo-Huffman codec: map words onto the shortest available capital literals.

Following specification.md, the final encoding layer assigns nouns onto
capital literals (A, B, ..., Z, AA, AB, ...) so that the most frequent words
receive the shortest codes, mimicking Huffman coding's "short code for the
frequent symbol" idea.
"""

from __future__ import annotations

import itertools
from collections import Counter
from string import ascii_uppercase


def generate_symbols(start_length: int = 1):
    """Yield A, B, ..., Z, AA, AB, ..., ZZ, AAA, ... indefinitely."""
    length = start_length
    while True:
        for combo in itertools.product(ascii_uppercase, repeat=length):
            yield "".join(combo)
        length += 1


def build_pseudo_huffman(words: list[str]) -> dict[str, str]:
    """Build a word -> symbol dictionary.

    The most frequent word gets "A", the second most frequent "B", and so on.
    This guarantees O(1) lookup per word and keeps the encoded text short.
    """
    counts = Counter(words)
    mapping: dict[str, str] = {}
    for (word, _count), symbol in zip(counts.most_common(), generate_symbols()):
        mapping[word] = symbol
    return mapping
