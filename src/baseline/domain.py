"""Domain-relevance layer: zero-shot classification of normal nouns.

Decides, for each *normal noun* (`NOUN`), whether it is domain-relevant and
must therefore survive compression untouched, or is "generic" and fair game
for the pseudo-Huffman encoding layer.

Mechanism: an MNLI fine-tuned transformer (DistilBERT-MNLI by default) is used
through the HuggingFace `zero-shot-classification` pipeline — no fine-tuning,
no labeled dataset.  The noun's sentence (with the noun in parentheses) is the
premise; the domain description and an everyday anchor are the candidate
labels::

    premise            : "The (function) returns a matrix while the apples sit in the basket."
    candidate_labels   : ["mathematics", "everyday life"]
    hypothesis         : "This example is about mathematics."

The pipeline scores each candidate via *cross-attention entailment* between the
premise and the hypothesis, then softmax-normalizes over the labels.  A noun is
domain-relevant when the domain label's probability is >= the threshold.

This exploits the pretrained weights and attention directly: novel nouns are
judged by their context, never requiring a dictionary or a trained classifier.

Tips: use a short, coherent domain phrase (a single word works best); multi-
word conjunctions ("mathematics and programming") weaken the entailment signal.
Tune `--domain-threshold` after inspecting the `relevant nouns` report line.
"""

from __future__ import annotations

from collections.abc import Iterable

# Anchor label the generic nouns are pulled toward.  The relevance score is the
# domain label's softmax share, so this anchor is what "not relevant" competes
# against.
NEGATIVE_ANCHOR = "everyday life"

HYPOTHESIS_TEMPLATE = "This example is about {}."


class ZeroShotNLIClassifier:
    """Lazily-loaded zero-shot classifier scoring noun-in-context vs a domain."""

    def __init__(
        self,
        model: str = "typeform/distilbert-base-uncased-mnli",
        hypothesis: str = "mathematics",
        threshold: float = 0.5,
    ) -> None:
        self.model_name = model
        self.hypothesis = hypothesis
        self.threshold = threshold
        self._pipe = None

    def load(self) -> None:
        """Import transformers on first use, keeping the base install cheap."""
        if self._pipe is not None:
            return
        from transformers import pipeline

        self._pipe = pipeline("zero-shot-classification", model=self.model_name)

    def is_relevant(self, marked_sentences: Iterable[str]) -> list[bool]:
        """Judge one sentence per noun.

        Each input is the noun's sentence with that noun wrapped in
        parentheses (the premise).  Returns True when the domain label scores
        >= threshold against the everyday anchor.
        """
        sentences = list(marked_sentences)
        if not sentences:
            return []
        self.load()

        outputs = self._pipe(
            sentences,
            candidate_labels=[self.hypothesis, NEGATIVE_ANCHOR],
            hypothesis_template=HYPOTHESIS_TEMPLATE,
        )
        return [
            dict(zip(out["labels"], out["scores"]))[self.hypothesis] >= self.threshold
            for out in outputs
        ]
