"""Domain-relevance classifier layer: per-noun binary transformer model.

Decides, for each *normal noun* (`NOUN`), whether it is domain-relevant and
must therefore survive compression untouched, or is "generic" and fair game
for the pseudo-Huffman encoding layer.

Model: a small HuggingFace sequence classifier — DistilBERT by default,
BERT-tiny (`prajjwal1/bert-tiny`) is supported via the `--domain-model`
flag.  The model must be fine-tuned (see `train_domain.py`); the base
checkpoint produces arbitrary predictions until trained.

Input convention: the target noun is wrapped in parentheses inside its
sentence, so the model always knows which noun is being judged::

    "mark the (function) is called twice"      -> relevant (label 1)
    "I put the (apples) into the basket"        -> not relevant (label 0)
"""

from __future__ import annotations

from typing import Iterable


class DomainClassifier:
    """Lazily-loaded HuggingFace binary classifier over single nouns."""

    def __init__(
        self,
        model: str = "distilbert-base-uncased",
        threshold: float = 0.5,
    ) -> None:
        self.model_name = model
        self.threshold = threshold
        self._tokenizer = None
        self._model = None

    def load(self) -> None:
        """Import transformers / torch on first use, so the base dependency
        set stays cheap when the domain layer is disabled."""
        if self._tokenizer is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=2
        )

    def is_relevant(self, marked_sentences: Iterable[str]) -> list[bool]:
        """Classify one sentence per noun.

        Each input is the noun's sentence with that noun wrapped in
        parentheses.  Returns True when the noun is predicted domain-relevant
        (probability >= threshold).
        """
        sentences = list(marked_sentences)
        if not sentences:
            return []
        self.load()

        import torch

        inputs = self._tokenizer(
            sentences,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        self._model.eval()
        with torch.no_grad():
            logits = self._model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[:, 1].tolist()
        return [p >= self.threshold for p in probs]