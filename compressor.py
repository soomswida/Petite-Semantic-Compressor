"""The compression unit: a multi-layer, grammar-aware pipeline over spaCy.

Each encoding layer owns its own dictionary (hash table), giving O(1) lookups:

    1. LogicalLayer   - number words -> digits, conjunctions -> symbols
    2. TargetLayer    - pick *noun chunks* (spaCy `noun_chunks`) to encode:
                        a chunk is kept verbatim when it carries a number/
                        percent/currency, overlaps a quantity-family NER span,
                        contains an arithmetic keyword (discount, cost, price,
                        ...), or the zero-shot NLI layer (DistilBERT-MNLI, see
                        domain.py) judges its head noun domain-relevant.
                        Everything else -- proper-noun chunks always, plus the
                        NLI-irrelevant remainder -- becomes one pseudo-Huffman
                        symbol.
    3. PruningLayer   - grammar-aware filtering (dependency tree pruning):
                        drop adverbs (negations are preserved) and, optionally,
                        determiners
    4. NounLayer      - pseudo-Huffman: noun chunks -> A, B, ..., AB

The order follows specification.md: obvious redundancy first (rules that need
verification), then the final pseudo-Huffman coding layer.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable

import spacy
from spacy.tokens import Span

from .encoding import build_pseudo_huffman
from .logical import (
    ARITHMETIC_KEYWORDS,
    LOGICAL_MAP,
    NEGATION_ADVERBS,
    OPERATORS,
    is_number_word,
    number_run_value,
)

# Nouns spaCy mis-tags (e.g. "back" in "back to school") that are not real
# entities and must never be encoded into a letter.
NON_ENCODABLE_NOUNS = {"back"}

# spaCy NER labels whose spans mark a quantity/amount/date/timestamp.  Any
# noun chunk overlapping such a span is kept verbatim: a measurement unit
# ("hour", "miles", "feet") embedded in a tagged phrase like "60 miles per
# hour" would otherwise leak into the encoder even though no NUM sits in the
# same chunk.
QUANTITY_ENTITY_LABELS = {
    "MONEY",
    "PERCENT",
    "QUANTITY",
    "TIME",
    "DATE",
    "CARDINAL",
    "ORDINAL",
}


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
        keep_nouns: Iterable[str] = (),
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
        # Arithmetic keywords always survive; user additions extend them.
        self.keep_nouns = ARITHMETIC_KEYWORDS | {k.lower() for k in keep_nouns}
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
        encoded = self._target_chunks(doc, logical)
        encoded_tokens = {t.i for chunk in encoded for t in chunk}
        pruned = self._pruned_tokens(doc, encoded_tokens, logical)
        noun_map = self._build_noun_map(encoded)

        chunk_list = list(doc.noun_chunks)
        span_tokens: set[int] = set()
        for chunk in chunk_list:
            span_tokens.update(t.i for t in chunk if not t.is_space)
        uncovered = [
            t
            for t in doc
            if t.is_alpha and t.pos_ == "NOUN" and t.i not in span_tokens
        ]
        chunks_total = len(chunk_list) + len(uncovered)

        self._stats.update({
            "doc_tokens": len(doc),
            "word_tokens": sum(1 for t in doc if not t.is_space),
            "chunks_total": chunks_total,
            "chunks_encoded": len(encoded),
            "chunks_kept": chunks_total - len(encoded),
            "pruned": len(pruned),
            "logical_replaced": sum(1 for v in logical.values() if v),
            "orig_chars": len(text),
        })

        out = self._reconstruct(doc, pruned, logical, encoded, noun_map)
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

    def _target_chunks(self, doc, logical: dict[int, str]) -> list[Span]:
        """Layer (2) candidates: the noun chunks to pseudo-Huffman encode.

        A chunk is *kept* verbatim when it:
          - overlaps a logical replacement, or contains a number, symbol,
            pronoun or non-alpha token (digits/percent/currency must survive),
          - overlaps a quantity-family NER span (MONEY/PERCENT/QUANTITY/
            TIME/DATE/CARDINAL/ORDINAL -- protects measurement units inside
            phrases like "60 miles per hour"),
          - contains an arithmetic keyword or predesignated lemma,
          - is a spaCy misparse (e.g. "back" in "back to school"), or
          - the zero-shot domain layer (if enabled) judges its head relevant.
        Proper-noun chunks are always encoded; the rest is left to the NLI
        layer when enabled, and encoded otherwise.  Noun tokens spaCy did not
        group into a chunk fall back to 1-token chunks.
        """
        encoded: list[Span] = []
        seen: set[int] = set()
        chunk_tokens: set[int] = set()
        quantity_tokens = self._quantity_entity_tokens(doc)
        for chunk in doc.noun_chunks:
            toks = [t for t in chunk if not t.is_space]
            chunk_tokens.update(t.i for t in toks)
            if not toks:
                continue
            if toks[0].text.lower() == "how":
                # interrogative noun phrase ("How many apples") -- spaCy
                # swallows "How" into the chunk; encoding it destroys the
                # question.
                continue
            if any(t.i in logical for t in toks):
                continue
            if any(not t.is_alpha or t.pos_ in {"NUM", "SYM", "PRON"} for t in toks):
                continue
            if any(t.i in quantity_tokens for t in toks):
                continue
            if any(
                t.lemma_.lower() in self.keep_nouns
                or t.lemma_.lower() in self.noun_layer.predesignated
                for t in toks
            ):
                continue
            if chunk.root.lemma_.lower() in NON_ENCODABLE_NOUNS:
                continue
            if chunk.root.pos_ != "PROPN" and self._chunk_relevant(chunk):
                continue
            encoded.append(chunk)
            seen.update(t.i for t in toks)

        for tok in doc:
            if tok.i in seen or tok.i in chunk_tokens or not tok.is_alpha:
                continue
            if tok.pos_ != "NOUN" or tok.i in logical:
                continue
            if (
                tok.lemma_.lower() in self.keep_nouns
                or tok.lemma_.lower() in self.noun_layer.predesignated
            ):
                continue
            if tok.lemma_.lower() in NON_ENCODABLE_NOUNS:
                continue
            if tok.i in quantity_tokens:
                continue
            if self.domain is not None and self._token_relevant(tok):
                continue
            encoded.append(doc[tok.i : tok.i + 1])
            seen.add(tok.i)
        return encoded

    @staticmethod
    def _quantity_entity_tokens(doc) -> set[int]:
        """Token indices covered by quantity-family NER spans."""
        return {
            t.i
            for ent in doc.ents
            if ent.label_ in QUANTITY_ENTITY_LABELS
            for t in ent
        }

    def _chunk_relevant(self, chunk: Span) -> bool:
        """True when the zero-shot domain layer keeps `chunk` verbatim.

        The premise is a context window around the chunk with the chunk in
        parentheses, so the judgment stays focused (a full sentence drags
        everyday nouns into the domain; a bare chunk gives too little signal).
        """
        if self.domain is None:
            return False
        return self.domain.is_relevant([self._marked_chunk_window(chunk)])[0]

    def _marked_chunk_window(self, chunk: Span, radius: int = 4) -> str:
        """Context window around `chunk` with its tokens in parentheses."""
        toks = [t for t in chunk.sent if not t.is_space]
        positions = [
            i for i, t in enumerate(toks) if chunk.start <= t.i < chunk.end
        ]
        lo = max(0, positions[0] - radius)
        hi = min(len(toks), positions[-1] + radius + 1)
        target = set(range(chunk.start, chunk.end))
        return " ".join(
            f"({t.text})" if t.i in target else t.text
            for t in toks[lo:hi]
        )

    def _token_relevant(self, tok) -> bool:
        """Chunk-less noun fallback: same judgment on a context window."""
        if self.domain is None:
            return False
        return self.domain.is_relevant([self._marked_window(tok)])[0]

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

    def _pruned_tokens(self, doc, encoded_tokens: set[int], logical: dict[int, str]) -> set[int]:
        """Grammar-aware filtering (dependency tree pruning).

        - drop adverbs (preserving negations for semantic safety)
        - drop adjectives that modify an encoded chunk (redundant: the chunk
          already collapses to a symbol, but kept for stats clarity)
        - optionally drop determiners
        Tokens inside encoded chunks are skipped: the chunk replaces them.
        """
        pruned: set[int] = set()
        for tok in doc:
            if tok.is_space or tok.is_punct or tok.i in encoded_tokens:
                continue
            if tok.i in logical:
                continue
            if self.prune_adverbs and tok.pos_ == "ADV":
                if self.keep_negation_adverbs and self._is_negation(tok):
                    continue
                if self._is_question_measure(tok):
                    continue
                pruned.add(tok.i)
                continue
            if self.prune_adjectives and tok.pos_ == "ADJ":
                if tok.head.i in encoded_tokens and tok.dep_ in {"amod", "nmod"}:
                    pruned.add(tok.i)
                    continue
            if not self.keep_determiners and tok.pos_ == "DET":
                pruned.add(tok.i)
        return pruned

    def _build_noun_map(self, encoded_chunks: list[Span]) -> dict[str, str]:
        """Fit the pseudo-Huffman dictionary on the encoded noun chunks.

        Chunks are keyed by their joined lemmas, so two occurrences of the
        same entity ("an instrument" twice) share one symbol.  `surfaces`
        keeps the most frequent surface form for decompression.
        """
        keys: list[str] = []
        surfaces: dict[str, list[str]] = defaultdict(list)
        for chunk in encoded_chunks:
            key = " ".join(t.lemma_.lower() for t in chunk if not t.is_space)
            keys.append(key)
            surfaces[key].append(chunk.text)

        mapping = build_pseudo_huffman(keys)
        self.noun_layer.dictionary = mapping
        self.noun_layer.surfaces = {
            key: Counter(forms).most_common(1)[0][0]
            for key, forms in surfaces.items()
        }
        return mapping

    # ------------------------------------------------------------------ #
    # Reconstruction                                                     #
    # ------------------------------------------------------------------ #

    def _reconstruct(
        self,
        doc,
        pruned: set[int],
        logical: dict[int, str],
        encoded_chunks: list[Span],
        noun_map: dict[str, str],
    ) -> str:
        parts: list[str] = []
        chunk_by_start = {chunk.start: chunk for chunk in encoded_chunks}
        i = 0
        n = len(doc)
        while i < n:
            tok = doc[i]
            if tok.is_space:
                parts.append(tok.text)
                i += 1
                continue
            chunk = chunk_by_start.get(i)
            if chunk is not None:
                key = " ".join(t.lemma_.lower() for t in chunk if not t.is_space)
                parts.append(noun_map[key])
                parts.append(doc[chunk.end - 1].whitespace_)
                i = chunk.end
                continue
            if i in logical:
                rep = logical[i]
                if rep:
                    parts.append(rep)
                    parts.append(tok.whitespace_)
                i += 1
                continue
            if i in pruned:
                i += 1
                continue
            parts.append(tok.text)
            parts.append(tok.whitespace_)
            i += 1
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
            # Symbols are always emitted as standalone whitespace-delimited
            # tokens, so only match isolated capital runs (a bare "A", never
            # the leading "An" of a sentence).
            out = re.sub(
                r"(?<![A-Za-z])[A-Z]{1,6}(?![A-Za-z])",
                lambda m: reverse_nouns.get(m.group(0), m.group(0)),
                out,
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
    def _is_question_measure(tok) -> bool:
        """Measure adverb in a "How <far|long|fast> ...?" question (e.g. "How
        far does it travel?").  spaCy parses "How" as a child of the adverb;
        dropping it would destroy the question."""
        return any(c.text.lower() == "how" for c in tok.children)

    @staticmethod
    def _near_number(tok) -> bool:
        neighbours = list(tok.children) + [tok.head]
        return any(c.pos_ == "NUM" or is_number_word(c.text) for c in neighbours)

    def report(self) -> str:
        s = self._stats
        lines = [
            f"tokens            : {s.get('word_tokens')} words / {s.get('doc_tokens')} spaCy tokens",
            f"noun chunks       : {s.get('chunks_encoded')} of {s.get('chunks_total')} encoded",
            f"chunks kept       : {s.get('chunks_kept')} (arithmetic/NLI/numeric)",
            f"pruned tokens     : {s.get('pruned')}",
            f"logical replaced  : {s.get('logical_replaced')}",
            f"chars             : {s.get('orig_chars')} -> {s.get('compressed_chars')}",
            f"ratio             : {s.get('ratio', 0):.3f}",
        ]
        if self.domain is None:
            lines.append(
                "domain layer      : INACTIVE (no NLI) — remaining noun chunks are "
                "encoded; pass --domain-model + --domain-hypothesis to keep "
                "domain-relevant nouns verbatim"
            )
        else:
            lines.append(
                f"domain layer      : ACTIVE (hyp={self.domain.hypothesis!r}, "
                f"threshold={self.domain.threshold})"
            )
        return "\n".join(lines)
