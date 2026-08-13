# Development Log — Prompt Compression Unit (`baseline`)

Challenges encountered and resolved while building the multi-layer semantic
compressor. Reverse-chronological; each entry: problem → root cause → fix.

---

## 2026-08-13 — Domain layer: zero-shot NLI (DistilBERT-MNLI)

**Goal.** Replace the fine-tuned 2-label classifier with a zero-shot approach
so the layer exploits pretrained weights + attention without a labeled dataset.

### Challenge 1 — Raw entailment scores were 0.0 for everything

**Problem.** Using the MNLI model directly (`pipeline("text-classification",
function_to_apply="softmax")`) and thresholding the `ENTAILMENT` score returned
~0.0 even for `"This is a math (theorem) about prime numbers"` vs
`"This text is about mathematics."`.

**Root cause.** A small MNLI model (DistilBERT) only entails when the premise
*explicitly* supports the hypothesis. `"The (function) returns a matrix"` does
not literally entail `"about mathematics"`, so everything collapses to NEUTRAL.

**Fix.** Switch to the HuggingFace `zero-shot-classification` pipeline, which
softmax-normalizes the entailment logits **across candidate labels**
(`["mathematics", "everyday life"]`). The *relative* score is far more robust
than an absolute entailment threshold.

### Challenge 2 — Hypothesis phrasing matters more than expected

**Problem.** `"mathematics and programming"` produced 0.0 entailment even for
`"theorem about prime numbers"`, while `"mathematics"` alone scored 0.99.

**Root cause.** Multi-word conjunctive hypotheses dilute the MNLI signal; the
model performs best with short, coherent single-word labels.

**Fix.** Documented "single word / short phrase" guidance in `README.md`;
default hypothesis is now `"mathematics"`. The domain phrase is user-supplied
via `--domain-hypothesis` anyway.

### Challenge 3 — Whole-sentence premise contaminated the judgment

**Problem.** With the full sentence as premise, `"The function returns a
matrix while the apples sit in the basket."` made the *apples* score
0.53 (>= threshold) — the math context dragged an everyday noun into the domain.

**Root cause.** The per-noun judgment was diluted by the rest of the sentence.

**Fix.** Use a **context window** (radius 4) around the target noun instead of
the full sentence (`_marked_window` in `compressor.py`). Separation improved
dramatically: `function` 0.58 / `matrix` 0.59 (kept), `apples` 0.40 /
`basket` 0.48 (encoded).

### Challenge 4 — `transformers` 5.x broke the model repos

**Problem.** `AutoTokenizer.from_pretrained("prajjwal1/bert-tiny")` failed with
"Couldn't instantiate the backend tokenizer".

**Root cause.** transformers 5 removed legacy slow-tokenizer support; old
checkpoints without `tokenizer.json` no longer load.

**Fix.** Pin `transformers>=4.36,<5` in the `domain` extra.

---

## 2026-08-12 — Domain layer v1: fine-tuned classifier (superseded)

**Challenge — fine-tuning is a "soft dictionary".** Training on a few hundred
labeled nouns mostly memorized the label set; the pretrained weights did little
work. Rejected in favor of zero-shot NLI (above). Also hit practical snags:
- `Trainer` required `accelerate` (added to extras, later dropped when the
  fine-tune path was removed).
- `evaluation_strategy` renamed to `eval_strategy` in transformers 4.57.
- The default data collator does not pad; needed `DataCollatorWithPadding`.

**Model choice — DistilBERT vs BERT-tiny.** BERT-tiny (2 layers) is too weak
for a semantic judgment, and mis-encoding a domain noun destroys meaning — an
asymmetric cost. Chose DistilBERT; BERT-tiny remains a one-flag swap.

---

## 2026-08-12 — Project plumbing

### `python -m baseline` from `/baseline` itself

**Problem.** The package lives *at* `/baseline`; running `python -m baseline`
from inside it failed (`No module named baseline`), and `PYTHONPATH=..` was
fragile.

**Fix.** Made `/baseline` an installable project (`pyproject.toml` with
`[tool.setuptools.package-dir] baseline = "."`) + editable install, so
`python -m baseline` works from any directory after `uv sync`.

### `decompress` crashed for every input

**Problem.** `AttributeError: 'Namespace' object has no attribute
'predesignated'` — `_compressor_from_args` read flags (`predesignated`,
`no_prune`, `drop_*`, `no_logical`) that only exist on the `compress`
subparser.

**Fix.** Read them via `getattr(args, name, default)`.

### uv migration

**Problem.** The spaCy model `en_core_web_sm` is **not on PyPI**; a bare
`uv sync` would prune it (and 3.8.0 wheels cap `requires-python`).

**Fix.** Declared the model as a direct wheel dependency from the official
spaCy-models GitHub release, so `uv sync` installs and locks it.

### The `.gitignore` "erased uv config" scare

`prompt_compressor.egg-info` is a disposable setuptools build artifact. It was
never tracked; ignoring `*.egg-info/` is correct and `uv sync` works without it.

---

## 2026-08-05 — Noun-target bug: `PRON` vs `PROPN`

**Problem.** A guard `if tok.pos_ != "PRON": continue` inverted the intent and
combined with `if tok.pos_ not in NOUN_POS` made `targets` always empty — no
nouns were ever encoded.

**Root cause.** The POS tag `PRON` means *pronoun* (`he`, `she`, `it`); proper
nouns are `PROPN`. The author had intended "proper nouns only".

**Fix.** Use `PROPN`; later generalized into "encode PROPN always, encode a
normal noun only when the domain layer calls it irrelevant" (and conservatively
preserve normal nouns when the domain layer is off — an early version regressed
to encoding *all* nouns).
