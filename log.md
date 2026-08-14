# Development Log — Prompt Compression Unit (`baseline`)

Challenges encountered and resolved while building the multi-layer semantic
compressor. Reverse-chronological; each entry: problem → root cause → fix.

---

## 2026-08-14 — `src/` layout migration

**Problem.** The package lived at the repo root via the
`[tool.setuptools.package-dir] baseline = "."` quirk — the repo root doubled
as the `baseline` package, which is unconventional and risks accidental
imports of top-level files.

**Fix.** Moved the module files into `src/baseline/` (and the benchmark
sub-package into `src/benchmark/`), switched the package-dir mapping to
`"" = "src"`, reinstalled editable, and swept the docs' `file.py:line`
references to the new paths. One config gotcha surfaced: a table header and
its key must not share a line —
`[tool.setuptools.package-dir] "" = "src"` is invalid TOML; it must be split
into a header line and a key line.

**Verification.** `pytest` 20/20, the 100-question benchmark is unchanged
(No-NLI 0.7991 / With-NLI 0.8844), and `import baseline` resolves to
`src/baseline/`.

---

## 2026-08-13 — Python-convention pass: tests, lint, formatting

**Goal.** Bring the project in line with standard Python-project conventions
before sharing the source.

### Changes

- **`tests/` + pytest** — the regression suite moved from an ad-hoc script to
  `tests/test_compressor.py`: survivor + ratio-ceiling cases in both modes,
  NLI tests auto-skip when the `domain` extra is absent, plus library-API and
  CLI tests. `pytest` lives in a PEP 735 `[dependency-groups] dev` group.
- **ruff** — adopted as the lint + formatter (`[tool.ruff]`, `dev` group).
  Fixed the reported issues: `Iterable` imports → `collections.abc`,
  import/`__all__` sorting, combined duplicate `if` branches (SIM114/SIM102),
  list-splat for children+head (RUF005), and narrowed a blind `except`.
  `E501` is ignored (the formatter owns line length; the benchmark dataset
  and markdown templates have intentionally long lines).
- **Packaging** — added `keywords`/`classifiers`, and included `src/benchmark/`
  in `packages` so it ships with the wheel.
- **Robustness fix** — `examples/word_problem.py`'s `build_nli()` checked
  only the constructor, but the NLI layer imports `transformers` lazily, so
  it crashed mid-run when the extra was missing. Now it probes
  `import transformers` and skips the NLI section cleanly.

### Verification

`ruff check .` and `ruff format --check .` pass; `pytest` passes 20/20 (with
`--extra domain`); the 100-question benchmark re-run is **byte-identical** to
the pre-change snapshot in both modes.

---

## 2026-08-13 — Project slimming: dropped decompression and unused knobs

**Goal.** Make the unit as light as possible: one operation (compress), the
minimum viable CLI, and no dead code. `decompress` was the first casualty —
the CLI `decompress` was a documented no-op, and `Compressor.decompress`'s
logical half read `self.logical_layer.dictionary`, which was **never
populated** (logical replacements live in a local dict during `compress`).

### Removed

- **`decompress` entirely** — the CLI subcommand, `Compressor.decompress()`,
  the `NounLayer.surfaces` reverse-mapping plumbing, and the `Counter` /
  `defaultdict` bookkeeping that only fed it. Compression is now explicitly
  one-way/lossy (documented in README and LIMITATIONS).
- **`LogicalLayer`** — its `dictionary`/`reset()` were never used; the logical
  logic lives in `_logical_replacements`.
- **Unused toggles** — `--predesignated`, `--no-prune`, `--no-logical`,
  `--drop-determiners`, `--drop-negation-adverbs` (plus their constructor
  params and pipeline branches). Nothing exercised them. Safe defaults
  (prune on, logical on, negations kept, question-measure adverbs kept,
  determiners kept) are now hardcoded.
- **`requirements.txt`** — uv is canonical; the file was a vestigial fallback.
- **Stale `specification.md` docstring references** (file never existed).

### Kept

- `--keep-nouns` as the single extension knob for the arithmetic allowlist.
- The NLI domain layer as a lazy `--extra domain` (spaCy-only default install).
- `--report`, stdin/file input, and the three `--domain-*` flags.

### Verification

`examples/word_problem.py` passes in both modes, and the 100-question
benchmark re-run produced **byte-identical** compressed output for every
question in both modes (diffed against the pre-slimming `test_result.json`).

---

## 2026-08-13 — Making the aggressive "No NLI" pass safe: expanded allowlist + NER safety net

**Goal.** The No-NLI policy encodes every chunk the deterministic rules don't
protect. For word problems that was unsafe: `average speed` → a letter,
`perimeter of a rectangle` → `A of B`, `duration of the trip` → `B of C`.
Expand the safety net so the aggressive pass is reliable.

### Challenge 1 — Word-identity keywords can't see context

**Problem.** A keyword allowlist protects *abstract* arithmetic nouns
(`speed`, `perimeter`, `duration`), but measurement units inside quantity
phrases leaked anyway: `60 miles per hour` → `60 miles per C` because `hour`
was encoded while no `NUM` sat in its chunk.

**Fix.** Two-part deterministic safety net:
- **Expanded `ARITHMETIC_KEYWORDS`** (`src/baseline/logical.py`) grouped into money,
  quantity/measurement, arithmetic relations, and geometric measures
  (shape labels like `rectangle` deliberately excluded — recoverable from
  context).
- **NER overlap** (`_quantity_entity_tokens`, `src/baseline/compressor.py`): any chunk
  overlapping a spaCy quantity-family entity (`MONEY/PERCENT/QUANTITY/TIME/
  DATE/CARDINAL/ORDINAL`) is kept, protecting `hour`/`miles`/`feet` inside
  tagged spans like `60 miles per hour`. spaCy already runs NER — zero cost.

### Challenge 2 — Domain-dense text became near-incompressible

**Problem.** With the bigger allowlist, `The perimeter of a rectangle is 24
feet and its area is 35 square feet.` and `The total bill including tax came
to $48.50.` compress almost nothing (ratio 0.83–1.0).

**Fix.** Recognized this as *correct-by-design*, not over-keeping: when nearly
every noun is arithmetic there is nothing safe to drop. The regression harness
enforces a ratio ceiling (0.85) only on *entity-rich* examples (flute,
perimeter, train); domain-dense examples (car, bill) assert survivors only.
With NLI active, `rectangle` is legitimately kept too, so no ceiling there.

### Challenge 3 — Pruning destroyed question words

**Problem.** `How far does it travel?` → `How does it travel?`: the pruning
layer dropped the adverb `far`. Exposed while adding the `car` regression.

**Root cause.** The prune-all-adverbs rule treated measure adverbs like
`originally` — but `far`/`long`/`fast` are semantically essential in "How
<measure> …?" questions. spaCy parses `How` as a child (`advmod`) of the
adverb.

**Fix.** `_is_question_measure` (`src/baseline/compressor.py`): an adverb with a `how`
child survives pruning. `How far does it travel?` now round-trips intact.

A sibling bug surfaced in the same family: spaCy groups `How many apples`
into a single noun chunk *including* `How`, so the whole phrase encoded to a
letter — `How many apples are there?` → `A are there?`. Fixed by keeping any
chunk that begins with `how` (`_target_chunks`): interrogative noun phrases
are never encoded.

### Result

| example | no-NLI ratio | survivors asserted |
|---|---|---|
| flute | 0.681 | discount, cost, price, sale, 15%, $306 |
| car | 0.956 | speed, miles, hour, far |
| perimeter | 0.831 | perimeter, area, feet |
| train | 0.726 | duration, 3:15 pm, 5:45 pm |
| bill | 1.000 | bill, tax, rate, $48.50, 8% |

`examples/word_problem.py` runs both modes and fails on any missing survivor
or any entity-rich ratio above 0.85.

---

## 2026-08-13 — Word problems: allowlist + chunk-level encoding

**Goal.** Make the compressor actually compress a math word problem (the
"instrument store / 10% discount / flute for $306" case) instead of leaving
every common noun untouched, while never discarding the arithmetic structure.

### Challenge 1 — The domain layer was inert unless flags were passed

**Problem.** Running the CLI plainly (`python -m baseline compress "…"`)
encoded only proper nouns; all common nouns survived, ratio ~0.95. The NLI
unit only activates with `--domain-model` + `--domain-hypothesis`, so the
"zero-shot unit" was silent by default.

**Fix.** `report()` now prints a loud `domain layer : INACTIVE` line when the
unit is off, so the behavior is self-evident. (Activation is still opt-in.)

### Challenge 2 — Topical NLI can't decide what a word problem needs kept

**Problem.** "Is this noun about mathematics?" is the wrong question: in a
word problem *every* noun is topical. At threshold 0.3 nothing was encoded,
at 0.7 everything was — including `original cost` and `discounted price`,
destroying the problem. There was no threshold that kept the arithmetic words
and encoded the entity labels.

**Fix.** Introduce a deterministic keep-allowlist, `ARITHMETIC_KEYWORDS`
(`discount`, `cost`, `price`, `sale`, `percent`, ...) in `src/baseline/logical.py`
(extensible via `--keep-nouns`). These lemmas are never judged by NLI and
never encoded. The NLI is demoted to the *ambiguous remainder* of chunks,
where it is reliable (e.g. `function`/`matrix` vs `basket`).

### Challenge 3 — Token-level encoding shredded noun phrases

**Problem.** "back to school sale" became `E to A F`: spaCy tags `back` as
`NOUN`, and the codec worked per-token, never per phrase.

**Fix.** The target layer now operates on spaCy **`noun_chunks`**:
- a chunk is kept when it contains a number/percent/currency/pronoun,
  an arithmetic keyword, a predesignated lemma, or a misparse (`back`);
- proper-noun chunks always encode; otherwise the NLI layer decides;
- chunk-less `NOUN` tokens fall back to 1-token chunks.

`_build_noun_map`/`_reconstruct` were rewritten to map whole chunks onto
symbols (`An instrument store` → `A`). The NLI premise also moved from a
radius-4 token slice to a **chunk-centered** window: a bare chunk gave too
little signal (function/matrix/apples all kept), the old single-noun window
was too noisy.

### Challenge 4 — Decompression mangled sentence-initial capitals

**Problem.** The reverse regex `[A-Z]{1,6}` matched the leading `An` of a
sentence, turning it into `all studentsn`.

**Fix.** Symbols are always emitted as standalone tokens, so the regex now
requires isolated capital runs (`(?<![A-Za-z])[A-Z]{1,6}(?![A-Za-z])`) — a
bare `A` is restored, the leading `An` is left alone.

### Result

Flute problem (no NLI): `An instrument store gives a 10% discount to A off
the original cost of an instrument. … B, a student at C, purchases D for
$306. …` — arithmetic keywords and figures survive, ratio ~0.68 (was ~0.95).
With NLI: `An instrument store` / `an instrument` / `a student` additionally
kept, ratio ~0.82.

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
the full sentence (`_marked_window` in `src/baseline/compressor.py`). Separation improved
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
