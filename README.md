# Prompt Compressor — baseline unit

A multi-layer, grammar-aware **semantic compression** pipeline built on spaCy.
It shortens a prompt while trying to keep it readable to both humans and LLMs.
Each layer owns its own dictionary (hash table), so every lookup is O(1).

---

## 1. How it compresses: the rule pipeline

Every input goes through one spaCy parse (`compress()` in `compressor.py:95`),
which yields tokens, POS tags, lemmas and a dependency tree. Then a fixed
sequence of layers is applied:

```
text
 └─ spaCy parse (en_core_web_sm)                  compressor.py:97
     ├─ 1. Logical layer    number words → digits, conjunctions → symbols
     ├─ 2. Target selection  PROPER NOUNS always; NORMAL NOUNS stay unless
     │                      the domain classifier calls them irrelevant
     ├─ 3. Domain layer     optional zero-shot NLI (DistilBERT-MNLI): nouns
     │                      entailing the domain hypothesis (e.g. "function")
     │                      are kept; the rest become encodable
     ├─ 4. Pruning layer    drop adverbs, drop adjectives on encoded nouns,
     │                      optionally drop determiners
     └─ 5. Noun layer       pseudo-Huffman: encoded nouns → A, B, ..., Z, AA...
```

### Layer 1 — Logical symbols  (`_logical_replacements`, `compressor.py:123`)

Encodes small, mechanical words into compact symbols so the model still reads
them fluently.

- **Number words → digits.** A run of number words ("two hundred and three")
  becomes a digit string (`"203"`). Ordinals keep their suffix: `first` → `1st`
  (table and parser in `logical.py`, `number_run_value` at `logical.py:163`).
- **Connectors / operators → symbols**, via `LOGICAL_MAP` (`logical.py:86`):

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
  (guard: `OPERATORS` in `logical.py:101`, checked in `compressor.py:165`).
- Proper nouns are never rewritten here (`compressor.py:164`).

### Layer 2 — Target selection  (`_target_nouns`, `compressor.py:186`)

Decides which words the final layer will encode:

- **Proper nouns are always encoded** (`Alice`, `Costco` → `A`, `B`). They
  rarely carry logic that matters for problem solving (names of
  people/places/products).
- **Common nouns are encoded only when the domain classifier says so**
  (Layer 3). With no classifier enabled they are conservatively preserved.
- Pronouns, predesignated nouns, logical words and number words are left alone.

### Layer 3 — Domain relevance  (`_domain_relevant_nouns`, `compressor.py:214`, `domain.py`)

An **optional** zero-shot layer that distinguishes domain-relevant nouns (e.g.
`function`, `matrix` — preserve!) from generic ones (e.g. `apple`, `basket` —
encodable). It is the HuggingFace `zero-shot-classification` pipeline on an
**MNLI cross-encoder** (DistilBERT fine-tuned on MNLI,
`typeform/distilbert-base-uncased-mnli`): no fine-tuning and no labeled
dataset needed — the pretrained weights and attention do the work.

- For each noun, a **context window** around it (radius 4, noun in
  parentheses) is the premise; the domain description and an everyday anchor
  are the candidate labels:
  `candidate_labels=["mathematics", "everyday life"]` →
  `"This example is about mathematics."`
- The pipeline scores each label via cross-attention entailment and softmax-
  normalizes. Nouns whose domain label scores `>= --domain-threshold`
  (default `0.5`) are preserved verbatim; the rest join the proper nouns in
  the pseudo-Huffman layer.
- The window (not the whole sentence) keeps the judgment focused on the noun,
  so a math-heavy sentence does not drag `apple` into the domain.
- Because relevance is *your* definition, you must supply it:
  `--domain-model` (the MNLI checkpoint) plus `--domain-hypothesis` (the
  domain phrase). This exploits pretraining + attention directly — novel
  nouns are judged by context, with no dictionary and no trained classifier.
- Alternative checkpoints: `facebook/bart-large-mnli` (most robust, ~1.6GB),
  `MoritzLaurer/deberta-v3-base-zeroshot-v2`.

### Layer 4 — Pruning  (`_pruned_tokens`, `compressor.py:243`)

Grammar-aware dependency-tree filtering of the "obvious redundancy" kind:

- **Adverbs are dropped** — except negations (`not`, `never`, ...), which are
  kept for semantic safety (`NEGATION_ADVERBS`, `logical.py:104`;
  `keep_negation_adverbs` flag).
- **Adjectives that modify an encoded noun** are dropped (checked via the
  dependency relations `amod` / `nmod`, `compressor.py:212`). Because only
  encoded nouns are considered, only adjectives on encoded nouns are candidates.
- **Determiners** (`a`/`an`/`the`) are dropped **optionally** (`--drop-determiners`).

### Layer 5 — Pseudo-Huffman encoding  (`_build_noun_map`, `compressor.py:216`)

The surviving nouns (proper nouns plus normal nouns the domain layer flagged as
irrelevant) are mapped onto the shortest available capital literal. It mimics
Huffman coding: the **most frequent** lemma gets the shortest symbol — `A`, then
`B`, ..., `Z`, then `AA`, `AB`, ... (`build_pseudo_huffman`, `encoding.py:25`).
The mapping is stored so decompression can reverse it.

### Reconstruction  (`_reconstruct`, `compressor.py:239`)

Re-emits the text: dropped tokens vanish, logical tokens become symbols, target
nouns become their letters, everything else is copied verbatim (preserving the
original whitespace).

### Decompression  (`decompress`, `compressor.py:266`)

Best-effort reverse pass using the dictionaries of the last run: symbols and
logical markers are restored to their words, capital letters are turned back
into the most frequent surface form. Known limitation: because codes are plain
capital literals they can be ambiguous with real uppercase words.

### Reference example

```
Alice bought two apples and three pears from Costco, because she needed them for the recipe.
→ A bought 2 apples & 3 pears from B, ∵ she needed them for the recipe.
```

(`Alice` → `A`, `Costco` → `B`, `two` → `2`, `three` → `3`, `and` → `&`,
`because` → `∵`; common nouns `apples/pears/recipe` and the pronoun `she` are
preserved.)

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

# Decompress a previously compressed string
uv run python -m baseline decompress "A bought 2 apples & 3 pears from B, ∵ she needed them for the recipe."

# Drop into the project's Python interpreter (spaCy available)
uv run python
```

### Choosing a domain hypothesis

The hypothesis is your definition of the domain — get it right and no data is
needed. **A short, coherent phrase (ideally a single word) works best**;
multi-word conjunctions like `"mathematics and programming"` weaken the
entailment signal. Check the `relevant nouns` line of `--report` and adjust
`--domain-threshold` accordingly. Because scores are relative to the
`everyday life` anchor, borderline nouns near the threshold are expected —
raise the threshold to preserve fewer nouns (more compression), lower it to
preserve more.

### Command reference

```
uv run python -m baseline {compress,decompress} [INPUT] [options]
uv run prompt-compressor {compress,decompress} [INPUT] [options]   # console-script alias
```

| argument                        | meaning                                                        |
|---------------------------------|----------------------------------------------------------------|
| `INPUT`                         | text, a file path (`--file`), or `-` for stdin                 |
| `--file`                        | treat `INPUT` as a file path                                    |
| `--report`                      | print compression statistics (compress only)                   |
| `--predesignated A,B,C`         | comma-separated lemmas never to encode                          |
| `--no-prune`                    | disable adjective/adverb pruning                                |
| `--no-logical`                  | disable logical-symbol encoding                                 |
| `--drop-determiners`            | drop `a` / `an` / `the`                                         |
| `--drop-negation-adverbs`       | erase negation adverbs (`not`, `never`, ...)                    |
| `--domain-model NAME`           | MNLI checkpoint for zero-shot relevance (needs `--extra domain`) |
| `--domain-hypothesis TEXT`      | domain description, e.g. "mathematics and programming" (required with `--domain-model`) |
| `--domain-threshold F`          | entailment probability threshold (default `0.5`)                 |

### Report fields

| field             | meaning                                              |
|-------------------|------------------------------------------------------|
| `tokens`          | spaCy token / word counts                            |
| `encoded nouns`   | nouns encoded, out of total nouns+proper nouns       |
| `relevant nouns`  | normal nouns preserved by the domain layer           |
| `pruned tokens`   | tokens removed by the pruning layer                  |
| `logical replaced`| symbols substituted by the logical layer             |
| `chars`           | original -> compressed character counts               |
| `ratio`           | compressed length / original length                  |

---

## File layout

| file          | role                                                        |
|---------------|-------------------------------------------------------------|
| `compressor.py`| the pipeline: `Compressor`, all layers, (de)compression      |
| `logical.py`   | number-word parsing and the logical-symbol tables            |
| `encoding.py`  | pseudo-Huffman symbol generator                              |
| `domain.py`    | zero-shot NLI noun-relevance layer (DistilBERT-MNLI cross-encoder) |
| `cli.py`       | argparse front-end (`compress` / `decompress` subcommands)  |
| `__main__.py`  | makes `python -m baseline` work                              |
| `requirements.txt` | optional pip/conda fallback (`-e .`, deps from pyproject) |
| `pyproject.toml`| uv project metadata, dependencies, `prompt-compressor` script |
| `uv.lock`      | pinned, reproducible dependency lockfile (generated by uv)  |
| `README.md`    | this manual                                                |
