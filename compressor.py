"""The compression unit: a multi-layer, grammar-aware pipeline over spaCy.

Each encoding layer owns its own dictionary (hash table), giving O(1) lookups:

    1. LogicalLayer   - number words -> digits, conjunctions -> symbols
    2. PruningLayer   - grammar-aware filtering (dependency tree pruning):
                        drop adjectives that modify encoded nouns and drop
                        adverbs (negations are preserved for safety)
    3. DomainLayer    - optional: zero-shot NLI cross-encoder (DistilBERT-MNLI)
                        keeps nouns that entail the domain hypothesis (e.g.
                        "function") verbatim (see domain.py)
    4. NounLayer      - pseudo-Huffman: proper nouns + irrelevant normal
                        nouns -> A, B, ..., AB

The order follows specification.md: obvious redundancy first (rules that need
verification), then the final pseudo-Huffman coding layer.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable

import spacy

from .encoding import build_pseudo_huffman
from .logical import (
    LOGICAL_MAP,
    NEGATION_ADVERBS,
    OPERATORS,
    is_number_word,
    number_run_value,
)

NOUN_POS = {"NOUN", "PROPN"}


@dataclass
class LogicalLayer:
    """Layer (2): encode logical symbols (numbers, conjunctions, operators)."""

    name: str = "logical"
    dictionary: dict[str, str] = field(default_factory=dict)

    def reset(self) -> None:
        self.dictionary = {}


@dataclass
class NounLayer:
    """Layer (3): pseudo-Huffman encoding of nouns and proper nouns.

    `dictionary` maps lemma -> capital literal (used for compression).
    `surfaces`   maps lemma -> most frequent surface form (used for
                 decompression so that number/case reads naturally).
    """

    name: str = "nouns"
    predesignated: set[str] = field(default_factory=set)
    dictionary: dict[str, str] = field(default_factory=dict)
    surfaces: dict[str, str] = field(default_factory=dict)

    def reset(self) -> None:
        self.dictionary = {}
        self.surfaces = {}


class Compressor:
    """Multi-layer semantic compressor built on spaCy."""

    def __init__(
        self,
        model: str = "en_core_web_sm",
        nlp=None,
        predesignated_nouns: Iterable[str] = (),
        prune_adjectives: bool = True,
        prune_adverbs: bool = True,
        keep_negation_adverbs: bool = True,
        keep_determiners: bool = True,
        encode_logical: bool = True,
        domain_model: str | None = None,
        domain_hypothesis: str | None = None,
        domain_threshold: float = 0.5,
    ) -> None:
        self.nlp = nlp if nlp is not None else spacy.load(model)
        self.prune_adjectives = prune_adjectives
        self.prune_adverbs = prune_adverbs
        self.keep_negation_adverbs = keep_negation_adverbs
        self.keep_determiners = keep_determiners
        self.encode_logical = encode_logical
        self.domain = None
        if domain_model:
            from .domain import ZeroShotNLIClassifier

            self.domain = ZeroShotNLIClassifier(
                domain_model,
                hypothesis=domain_hypothesis or "mathematics",
                threshold=domain_threshold,
            )

        self.logical_layer = LogicalLayer()
        self.noun_layer = NounLayer(predesignated={n.lower() for n in predesignated_nouns})
        self._stats: dict = {}

    # ------------------------------------------------------------------ #
    # Pipeline                                                           #
    # ------------------------------------------------------------------ #

    def compress(self, text: str) -> str:
        """Compress `text` and record per-layer dictionaries for decoding."""
        doc = self.nlp(text)
        self._stats = {}

        logical = self._logical_replacements(doc)
        targets = self._target_nouns(doc, logical)
        pruned = self._pruned_tokens(doc, targets, logical)
        noun_map = self._build_noun_map(doc, targets, pruned, logical)

        self._stats.update({
            "doc_tokens": len(doc),
            "word_tokens": sum(1 for t in doc if not t.is_space),
            "nouns_encoded": len(noun_map),
            "nouns_total": sum(1 for t in doc if t.pos_ in NOUN_POS),
            "pruned": len(pruned),
            "logical_replaced": sum(1 for v in logical.values() if v),
            "orig_chars": len(text),
        })

        out = self._reconstruct(doc, pruned, logical, noun_map)
        self._stats["compressed_chars"] = len(out)
        self._stats["ratio"] = len(out) / max(1, len(text))
        return out

    # ------------------------------------------------------------------ #
    # Layer computations                                                 #
    # ------------------------------------------------------------------ #

    def _logical_replacements(self, doc) -> dict[int, str]:
        """Layer (2). token index -> replacement ("" means "drop the token")."""
        replacements: dict[int, str] = {}
        if not self.encode_logical:
            return replacements

        i = 0
        n = len(doc)
        while i < n:
            tok = doc[i]
            if tok.is_space or tok.is_punct:
                i += 1
                continue

            if is_number_word(tok.text):
                j, words = i, []
                while j < n:
                    t = doc[j]
                    if t.is_space or t.is_punct:
                        break
                    if is_number_word(t.text):
                        words.append(t.text)
                        j += 1
                    elif (
                        t.text.lower() == "and"
                        and j + 1 < n
                        and is_number_word(doc[j + 1].text)
                    ):
                        words.append(t.text)
                        j += 1
                    else:
                        break
                value = number_run_value(words)
                if value is not None:
                    replacements[i] = value
                    for k in range(i + 1, j):
                        replacements[k] = ""
                    i = j
                    continue

            lower = tok.text.lower()
            if tok.pos_ != "PROPN" and lower in LOGICAL_MAP:
                if lower in OPERATORS and not self._near_number(tok):
                    i += 1
                    continue
                replacements[i] = LOGICAL_MAP[lower]

            i += 1
        return replacements

    def _target_nouns(self, doc, logical: dict[int, str]) -> set[int]:
        """Layer (3) candidates.

        Proper nouns are always encoded.  Normal nouns are encoded only when
        the zero-shot domain layer (if enabled) judges them irrelevant;
        relevant nouns (e.g. "function") are preserved verbatim.
        """
        proper: set[int] = set()
        nouns: set[int] = set()
        for tok in doc:
            if tok.is_space or tok.is_punct or not tok.is_alpha:
                continue
            if tok.pos_ not in NOUN_POS:
                continue
            if tok.i in logical:
                continue
            if tok.text.lower() in LOGICAL_MAP or is_number_word(tok.text):
                continue
            if tok.lemma_.lower() in self.noun_layer.predesignated:
                continue
            if tok.pos_ == "PROPN":
                proper.add(tok.i)
            else:
                nouns.add(tok.i)

        relevant = self._domain_relevant_nouns(doc, nouns)
        self._stats["nouns_relevant"] = len(relevant)
        return proper | (nouns - relevant)

    def _domain_relevant_nouns(self, doc, noun_candidates: set[int]) -> set[int]:
        """Noun token indices to preserve.  With no classifier, every normal
        noun is conservatively preserved; with one, only nouns predicted
        domain-relevant."""
        nouns = [t for t in doc if t.i in noun_candidates and t.pos_ == "NOUN"]
        if self.domain is None:
            return {t.i for t in nouns}
        if not nouns:
            return set()
        marked = [self._marked_window(t) for t in nouns]
        flags = self.domain.is_relevant(marked)
        return {t.i for t, keep in zip(nouns, flags) if keep}

    @staticmethod
    def _marked_window(tok, radius: int = 4) -> str:
        """Context window around `tok` with the target noun in parentheses.

        A window (rather than the whole sentence) keeps the domain judgment
        focused on the noun, so a math-heavy sentence does not drag an
        everyday noun into the domain."""
        toks = [t for t in tok.sent if not t.is_space]
        i = toks.index(tok)
        lo, hi = max(0, i - radius), min(len(toks), i + radius + 1)
        return " ".join(
            f"({t.text})" if t is tok else t.text for t in toks[lo:hi]
        )

    def _pruned_tokens(self, doc, targets: set[int], logical: dict[int, str]) -> set[int]:
        """Grammar-aware filtering (dependency tree pruning).

        - drop adverbs (preserving negations for semantic safety)
        - drop adjectives that modify an encoded noun (amod / nmod)
        - optionally drop determiners
        """
        pruned: set[int] = set()
        for tok in doc:
            if tok.is_space or tok.is_punct:
                continue
            if tok.i in logical:
                continue
            if self.prune_adverbs and tok.pos_ == "ADV":
                if self.keep_negation_adverbs and self._is_negation(tok):
                    continue
                pruned.add(tok.i)
                continue
            if self.prune_adjectives and tok.pos_ == "ADJ":
                if tok.head.i in targets and tok.dep_ in {"amod", "nmod"}:
                    pruned.add(tok.i)
                    continue
            if not self.keep_determiners and tok.pos_ == "DET":
                pruned.add(tok.i)
        return pruned

    def _build_noun_map(self, doc, targets, pruned, logical) -> dict[str, str]:
        """Fit the pseudo-Huffman dictionary on the surviving nouns."""
        lemmas: list[str] = []
        surfaces: dict[str, list[str]] = defaultdict(list)
        for tok in doc:
            if tok.i not in targets or tok.i in pruned or tok.i in logical:
                continue
            lemma = tok.lemma_.lower()
            lemmas.append(lemma)
            surfaces[lemma].append(tok.text)

        mapping = build_pseudo_huffman(lemmas)
        self.noun_layer.dictionary = mapping
        self.noun_layer.surfaces = {
            lemma: Counter(forms).most_common(1)[0][0]
            for lemma, forms in surfaces.items()
        }
        return mapping

    # ------------------------------------------------------------------ #
    # Reconstruction                                                     #
    # ------------------------------------------------------------------ #

    def _reconstruct(self, doc, pruned, logical, noun_map) -> str:
        parts: list[str] = []
        for tok in doc:
            if tok.is_space:
                parts.append(tok.text)
                continue
            if tok.i in logical:
                rep = logical[tok.i]
                if rep:
                    parts.append(rep)
                    parts.append(tok.whitespace_)
                continue
            if tok.i in pruned:
                continue
            symbol = noun_map.get(tok.lemma_.lower())
            if symbol:
                parts.append(symbol)
                parts.append(tok.whitespace_)
                continue
            parts.append(tok.text)
            parts.append(tok.whitespace_)
        return "".join(parts)

    # ------------------------------------------------------------------ #
    # Decompression                                                      #
    # ------------------------------------------------------------------ #

    def decompress(self, text: str) -> str:
        """Best-effort reverse pass using the dictionaries of the last run.

        Symbols and logical markers are restored; digits are left as digits.
        Note: because codes are plain capital literals they can be ambiguous
        with real uppercase words; this is a known limitation of the scheme.
        """
        out = text

        reverse_logical = {v: k for k, v in self.logical_layer.dictionary.items()}
        for symbol, word in reverse_logical.items():
            if not symbol:
                continue
            if symbol.isalpha():
                out = re.sub(rf"\b{re.escape(symbol)}\b", word, out)
            else:
                out = out.replace(symbol, word)

        reverse_nouns = {
            symbol: self.noun_layer.surfaces[lemma]
            for lemma, symbol in self.noun_layer.dictionary.items()
        }
        if reverse_nouns:
            out = re.sub(
                r"[A-Z]{1,6}", lambda m: reverse_nouns.get(m.group(0), m.group(0)), out
            )
        return out

    # ------------------------------------------------------------------ #
    # Helpers                                                            #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _is_negation(tok) -> bool:
        if tok.dep_ == "neg":
            return True
        return tok.text.lower() in NEGATION_ADVERBS or tok.lemma_.lower() in NEGATION_ADVERBS

    @staticmethod
    def _near_number(tok) -> bool:
        neighbours = list(tok.children) + [tok.head]
        return any(c.pos_ == "NUM" or is_number_word(c.text) for c in neighbours)

    def report(self) -> str:
        s = self._stats
        return (
            f"tokens            : {s.get('word_tokens')} words / {s.get('doc_tokens')} spaCy tokens\n"
            f"encoded nouns     : {s.get('nouns_encoded')} of {s.get('nouns_total')}\n"
            f"relevant nouns    : {s.get('nouns_relevant', 0)} (preserved by domain layer)\n"
            f"pruned tokens     : {s.get('pruned')}\n"
            f"logical replaced  : {s.get('logical_replaced')}\n"
            f"chars             : {s.get('orig_chars')} -> {s.get('compressed_chars')}\n"
            f"ratio             : {s.get('ratio', 0):.3f}"
        )
