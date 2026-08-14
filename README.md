# Prompt Compressor — baseline unit

A multi-layer, grammar-aware **semantic compression** pipeline built on spaCy.
It shortens a prompt while trying to keep it readable to both humans and LLMs.

---

## 1. How it compresses: the rule pipeline

Every input goes through one spaCy parse (`compress()` in `src/baseline/compressor.py:95`),
which yields tokens, POS tags, lemmas and a dependency tree. Then a fixed
sequence of layers is applied:

```
text
 └─ spaCy parse (en_core_web_sm)                  src/baseline/compressor.py
     ├─ 1. Logical layer    number words → digits, conjunctions → symbols
     ├─ 2. Target selection  choose which NOUN CHUNKS to encode: kept
     │                      verbatim when numeric/arithmetic, or judged
     │                      domain-relevant by the NLI layer
     ├─ 3. Domain layer     optional zero-shot NLI (DistilBERT-MNLI): noun
     │                      chunks entailing the domain hypothesis (e.g.
     │                      "function") are kept; the rest become encodable
     ├─ 4. Pruning layer    drop adverbs, optionally drop determiners
     └─ 5. Noun layer       pseudo-Huffman: encoded noun chunks → A, B, ..., AB
```

### Layer 1 — Logical symbols  (`_logical_replacements`, `src/baseline/compressor.py:123`)

Encodes small, mechanical words into compact symbols so the model still reads
them fluently.

- **Number words → digits.** A run of number words ("two hundred and three")
  becomes a digit string (`"203"`). Ordinals keep their suffix: `first` → `1st`
  (table and parser in `src/baseline/logical.py`, `number_run_value` at `src/baseline/logical.py:163`).
- **Connectors / operators → symbols**, via `LOGICAL_MAP` (`src/baseline/logical.py:86`):

  | word       | symbol |
  |------------|--------|
  | and        | `&`    |
  | or         | `\|`   |
  | versus     | `vs`   |
  | because    | `∵`    |
  | therefore  | `∴`    |
  | percent    | `%`    |
  | plus       | `+`    |
  | minus      | `-`    |
  | times      | `x`    |
  | equals     | `=`    |

- Operators (`plus`, `minus`, `times`, `equals`) are **only rewritten when next
  to a number**, so "times of our lives" is not mangled into "x of our lives"
  (guard: `OPERATORS` in `src/baseline/logical.py:101`, checked in `src/baseline/compressor.py:165`).
- Proper nouns are never rewritten here (`src/baseline/compressor.py:164`).

### Layer 2 — Target selection  (`_target_chunks`, `src/baseline/compressor.py`)

Decides which **noun chunks** the final layer will encode. A chunk is kept
verbatim when it:

- contains a **number, percent, currency or pronoun** (digits must survive),
- overlaps a **quantity-family NER span** (`MONEY`, `PERCENT`, `QUANTITY`,
  `TIME`, `DATE`, `CARDINAL`, `ORDINAL` — protects measurement units inside
  phrases like `60 miles per hour`),
- contains an **arithmetic keyword** (the deterministic allowlist
  `ARITHMETIC_KEYWORDS` in `src/baseline/logical.py`, grouped by money / quantity /
  geometry and extended with `--keep-nouns`),
- is a spaCy misparse such as `back` in "back to school", or
- the **domain layer** (Layer 3) judges its head noun domain-relevant.

Everything else is returned as an encodable chunk — proper-noun chunks
(`Julie`) always, the NLI-irrelevant remainder otherwise. Chunk-less `NOUN`
tokens fall back to 1-token chunks. Encoding **whole chunks** rather than
individual tokens is what keeps phrases like "back to school sale" intact
instead of shredding them into `E to A F`.

### Layer 3 — Domain relevance  (`_chunk_relevant` / `_marked_chunk_window`, `src/baseline/compressor.py`, `src/baseline/domain.py`)

An **optional** zero-shot layer that distinguishes domain-relevant chunks (e.g.
`function`, `matrix` — preserve!) from generic ones (e.g. `basket` —
encodable). It is the HuggingFace `zero-shot-classification` pipeline on an
**MNLI cross-encoder** (DistilBERT fine-tuned on MNLI,
`typeform/distilbert-base-uncased-mnli`): no fine-tuning and no labeled
dataset needed — the pretrained weights and attention do the work.

- For each chunk, a **context window** around it (radius 4, chunk tokens in
  parentheses) is the premise; the domain description and an everyday anchor
  are the candidate labels:
  `candidate_labels=["mathematics", "everyday life"]` →
  `"This example is about mathematics."`
- The pipeline scores each label via cross-attention entailment and softmax-
  normalizes. Chunks whose domain label scores `>= --domain-threshold`
  (default `0.5`) are preserved verbatim; the rest join the encodable set.
- The window (not the full sentence, not a bare chunk) keeps the judgment
  focused: a full sentence drags everyday nouns into the domain, while a bare
  chunk gives the model too little signal to separate `function` from `apple`.
- Arithmetic keywords are decided by the **deterministic allowlist**, not NLI —
  encoding `discount`/`cost`/`price` to a letter destroys a word problem, and
  MNLI's topical judgment on them is noise.
- Because relevance is *your* definition, you must supply it:
  `--domain-model` (the MNLI checkpoint) plus `--domain-hypothesis` (the
  domain phrase). This exploits pretraining + attention directly — novel
  nouns are judged by context, with no dictionary and no trained classifier.
- **Without the flags the layer is INACTIVE** and `--report` says so loudly;
  in that mode every non-arithmetic chunk is encoded.
- Alternative checkpoints: `facebook/bart-large-mnli` (most robust, ~1.6GB),
  `MoritzLaurer/deberta-v3-base-zeroshot-v2`.

### Layer 4 — Pruning  (`_pruned_tokens`, `src/baseline/compressor.py`)

Grammar-aware dependency-tree filtering of the "obvious redundancy" kind:

- **Adverbs are dropped** — except negations (`not`, `never`, ...), which are
  kept for semantic safety (`NEGATION_ADVERBS`, `src/baseline/logical.py:104`), and
  question-measure adverbs (`How far …?`) which are always preserved.
- Adjectives modifying an encoded chunk are dropped for clarity; an encoded
  chunk collapses to a single symbol anyway.

### Layer 5 — Pseudo-Huffman encoding  (`_build_noun_map`, `src/baseline/compressor.py`)

The surviving chunks (proper-noun chunks plus chunks the domain layer or
allowlist left encodable) are mapped onto the shortest available capital
literal. It mimics Huffman coding: the **most frequent** chunk key gets the
shortest symbol — `A`, then `B`, ..., `Z`, then `AA`, `AB`, ... (`build_pseudo_huffman`, `src/baseline/encoding.py:25`).
Keys are the chunk's joined lemmas, so two occurrences of the same entity
("an instrument" twice) share one symbol. The mapping is kept on the
instance for statistics and reuse.

### Reconstruction  (`_reconstruct`, `src/baseline/compressor.py`)

Re-emits the text: encoded chunks collapse to their symbol, dropped tokens
vanish, logical tokens become symbols, everything else is copied verbatim
(preserving the original whitespace).

### Reference example

```
Alice bought two apples and three pears from Costco, because she needed them for the recipe.
→ A bought 2 apples & 3 pears from B, ∵ she needed them for C.
```

(`Alice` → `A`, `Costco` → `B`, `two` → `2`, `three` → `3`, `and` → `&`,
`because` → `∵`; the numeric chunks `two apples` / `three pears` are preserved
because digits must survive, and the generic chunk `the recipe` is encoded.)

### Word-problem example

```
An instrument store gives a 10% discount to all students off the original cost of an instrument. During a back to school sale an additional 15% is taken off the discounted price. Julie, a student at the local high school, purchases a flute for $306. How much did it originally cost?
→ (no NLI) A gives a 10% discount to B off the original cost of C. During a back to school sale an additional 15% is taken off the discounted price. D, E at F, purchases G for $306. How much did it cost?
→ (with NLI) An instrument store gives a 10% discount to A off the original cost of an instrument. During a back to school sale an additional 15% is taken off the discounted price. B, a student at C, purchases D for $306. How much did it cost?
```

The arithmetic keywords (`discount`, `cost`, `price`, `sale`, the `10%`/`15%`/
`$306` figures) survive verbatim — they are the problem's structure. The
entity labels (`all students`, `Julie`, `the local high school`, `a flute`)
collapse to letters an LLM can still disambiguate from context. With the NLI
layer active (`--domain-model ... --domain-hypothesis mathematics`) the
scenario entities `An instrument store` / `an instrument` / `a student` are
preserved as well, at the cost of a higher compression ratio. See
`examples/word_problem.py` for the regression suite (survivors + a ratio
ceiling on the entity-rich examples) covering speed/miles, perimeter/area,
train durations and bill/tax problems.

---

## 2. CLI usage

### Setting up the environment

The project is managed with **uv**. `pyproject.toml` is the single source of
truth for dependencies, and `uv.lock` pins the exact resolution. All commands
below run from this directory (`baseline/`).

```bash
# 1. Install uv (if you don't have it yet):  https://docs.astral.sh/uv/
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Create the venv (.venv) and install everything from pyproject.toml:
#    the package itself, spaCy, and the en_core_web_sm model
cd baseline
uv sync

# (optional) to use the domain-relevance classifier, also install the
# transformers/torch extra:
uv sync --extra domain

# 3. Verify it all works
uv run python -m baseline compress "first test"   # → 1st test
```

The spaCy model (`en_core_web_sm`) is declared in `pyproject.toml` as a
wheel dependency from the official spaCy-models GitHub release, so `uv sync`
installs and locks it too — no separate `spacy download` step. To reinstall or
update dependencies later, just run `uv sync` again. The editable install of
the `baseline` package makes it importable **from any directory** — no
`PYTHONPATH` fiddling, no need to run from the parent folder.

### Running the commands

Once synced, run commands from `/baseline` with `uv run` (from another
directory, add `uv run --project /path/to/baseline`):

```bash
cd baseline

# Compress inline text
uv run python -m baseline compress "Alice bought two apples and three pears from Costco, because she needed them for the recipe."

# Same, via the installed console script
uv run prompt-compressor compress "Alice bought two apples and three pears from Costco, because she needed them for the recipe."

# Enable the zero-shot domain layer (requires: uv sync --extra domain)
uv run --extra domain python -m baseline compress "text..." \
    --domain-model typeform/distilbert-base-uncased-mnli \
    --domain-hypothesis mathematics

# ...with a tuned threshold / different MNLI checkpoint
uv run --extra domain python -m baseline compress "text..." \
    --domain-hypothesis mathematics --domain-threshold 0.6
uv run --extra domain python -m baseline compress "text..." \
    --domain-model facebook/bart-large-mnli --domain-hypothesis finance

# With a statistics report
uv run python -m baseline compress "text..." --report

# Read text from a file
uv run python -m baseline compress prompts.txt --file

# Read text from stdin
echo "some prompt text" | uv run python -m baseline compress -

# Drop into the project's Python interpreter (spaCy available)
uv run python
```

### Choosing a domain hypothesis

The hypothesis is your definition of the domain — get it right and no data is
needed. **A short, coherent phrase (ideally a single word) works best**;
multi-word conjunctions like `"mathematics and programming"` weaken the
entailment signal. Check the `chunks kept` line of `--report` and adjust
`--domain-threshold` accordingly. Because scores are relative to the
`everyday life` anchor, borderline chunks near the threshold are expected —
raise the threshold to keep fewer chunks (more compression), lower it to
keep more.

### Command reference

```
uv run python -m baseline compress [INPUT] [options]
uv run prompt-compressor compress [INPUT] [options]   # console-script alias
```

| argument                        | meaning                                                        |
|---------------------------------|----------------------------------------------------------------|
| `INPUT`                         | text, a file path (`--file`), or `-` for stdin                 |
| `--file`                        | treat `INPUT` as a file path                                    |
| `--report`                      | print compression statistics                                   |
| `--keep-nouns A,B,C`            | extra lemmas for the arithmetic keep-allowlist (never encoded)       |
| `--domain-model NAME`           | MNLI checkpoint for zero-shot relevance (needs `--extra domain`) |
| `--domain-hypothesis TEXT`      | domain description, e.g. "mathematics and programming" (required with `--domain-model`) |
| `--domain-threshold F`          | entailment probability threshold (default `0.5`)                 |

### Report fields

| field             | meaning                                              |
|-------------------|------------------------------------------------------|
| `tokens`          | spaCy token / word counts                            |
| `noun chunks`     | noun chunks encoded, out of total chunk spans        |
| `chunks kept`     | chunks preserved (arithmetic allowlist / NLI / numeric) |
| `pruned tokens`   | tokens removed by the pruning layer                  |
| `logical replaced`| symbols substituted by the logical layer             |
| `chars`           | original -> compressed character counts               |
| `ratio`           | compressed length / original length                  |
| `domain layer`    | `ACTIVE` (with hypothesis + threshold) or `INACTIVE` warning |

---

## 3. Using the compressor as a library

`baseline` is a normal installable Python package, so another project can import
and call it directly — no CLI required.

### Install

Add the local checkout as a dependency of the target project:

```bash
uv add --editable /path/to/baseline        # uv
pip install -e /path/to/baseline           # classic pip
# optional: install the NLI domain extra as well
uv add --editable "/path/to/baseline[domain]"
```

### Basic usage

```python
from baseline import Compressor

c = Compressor()  # No-NLI: spaCy only, no model download
compressed = c.compress(
    "Alice bought two apples and three pears from Costco, because she "
    "needed them for the recipe."
)
print(compressed)
# A bought 2 apples & 3 pears from B, ∵ she needed them for C.
```

`compress()` always returns a string. A single `Compressor` instance is
reusable across many prompts and keeps its own dictionary + stats:

```python
for prompt in prompts:
    out = c.compress(prompt)  # reuse the loaded spaCy model
```

### Options

The constructor mirrors the CLI flags:

- `keep_nouns` — extra lemmas for the arithmetic keep-allowlist (like
  `--keep-nouns`); these never get encoded.
- `domain_model`, `domain_hypothesis`, `domain_threshold` — enable the
  zero-shot NLI layer (requires the `domain` extra; lazy-loaded on first use).
- `model`, `nlp` — the spaCy model name, or a pre-loaded `nlp` object to
  share one parse model across many instances.

```python
c = Compressor(
    domain_model="typeform/distilbert-base-uncased-mnli",
    domain_hypothesis="mathematics",
)
```

### Statistics

`compress()` returns the compressed string; call `report()` for a
human-readable summary, or read the raw `_stats` dict:

```python
out = c.compress(text)
print(c.report())  # tokens / chunks / ratio / domain-layer status
print(c._stats["ratio"])  # compressed chars / original chars
```

### Performance notes

- The spaCy model is loaded once per `Compressor`. Reuse one instance (or pass
  a shared `nlp=`) for many calls to avoid re-loading.
- The NLI model (if enabled) is imported and downloaded lazily on the first
  relevant chunk, so the default install stays spaCy-only.
- Compression is one-way — there is no decompression pass; the trade-off and
  the With-NLI / No-NLI comparison are documented in `Docs/report.md`.

### Development

```bash
uv sync                     # base install + dev tools (pytest, ruff)
uv sync --extra domain      # + the NLI model stack (torch / transformers)
uv run pytest               # run the test suite (tests/)
uvx ruff check .            # lint
uvx ruff format .           # auto-format
uv run python examples/word_problem.py   # end-to-end smoke check
```

---

## File layout

| file          | role                                                        |
|---------------|-------------------------------------------------------------|
| `src/baseline/compressor.py`| the pipeline: `Compressor`, all layers, (de)compression      |
| `src/baseline/logical.py`   | number-word parsing, the logical-symbol tables, and the arithmetic keyword allowlist |
| `src/baseline/encoding.py`  | pseudo-Huffman symbol generator                              |
| `src/baseline/domain.py`    | zero-shot NLI noun-relevance layer (DistilBERT-MNLI cross-encoder) |
| `src/baseline/cli.py`       | argparse front-end (`compress` subcommand)          |
| `src/baseline/__main__.py`  | makes `python -m baseline` work                              |
| `examples/word_problem.py` | end-to-end smoke check that arithmetic keywords survive |
| `tests/test_compressor.py` | pytest regression + API suite (both modes)            |
| `src/benchmark/`      | 100-question dataset (`questions.py`) and evaluator (`evaluate.py`) |
| `pyproject.toml`| uv project metadata, dependencies, `prompt-compressor` script, ruff config |
| `uv.lock`      | pinned, reproducible dependency lockfile (generated by uv)  |
| `Docs/report.md` | research report: benchmark results, With-NLI / No-NLI trade-off |
| `Docs/analysis_experiment.md` | failure-mode analysis of the 100-question benchmark |
| `README.md`    | this manual                                                |
| `LICENSE`      | MIT license                                               |
