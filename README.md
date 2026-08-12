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
     ├─ 2. Target selection  only PROPER NOUNS are marked for encoding
     ├─ 3. Pruning layer    drop adverbs, drop adjectives on encoded nouns,
     │                      optionally drop determiners
     └─ 4. Noun layer       pseudo-Huffman: proper nouns → A, B, ..., Z, AA...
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

### Layer 2 — Target selection  (`_target_nouns`, `compressor.py:173`)

Decides which words the final layer will encode. Currently **only proper nouns
(`PROPN`) are selected** — the design rationale is:

- **Proper nouns are encoded** (`Alice`, `Costco` → `A`, `B`). They rarely carry
  logic that matters for problem solving (names of people/places/products).
- **Common nouns are preserved** (`function`, `matrix`, `recipe`). They often
  carry crucial semantics for the operation to be performed.
- Pronouns, predesignated nouns, logical words and number words are left alone.

### Layer 3 — Pruning  (`_pruned_tokens`, `compressor.py:193`)

Grammar-aware dependency-tree filtering of the "obvious redundancy" kind:

- **Adverbs are dropped** — except negations (`not`, `never`, ...), which are
  kept for semantic safety (`NEGATION_ADVERBS`, `logical.py:104`;
  `keep_negation_adverbs` flag).
- **Adjectives that modify an encoded noun** are dropped (checked via the
  dependency relations `amod` / `nmod`, `compressor.py:212`). Because only
  proper nouns are encoded, only adjectives on proper nouns are candidates.
- **Determiners** (`a`/`an`/`the`) are dropped **optionally** (`--drop-determiners`).

### Layer 4 — Pseudo-Huffman encoding  (`_build_noun_map`, `compressor.py:216`)

The surviving proper nouns are mapped onto the shortest available capital
literal. It mimics Huffman coding: the **most frequent** lemma gets the shortest
symbol — `A`, then `B`, ..., `Z`, then `AA`, `AB`, ... (`build_pseudo_huffman`,
`encoding.py:25`). The mapping is stored so decompression can reverse it.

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

The project runs on a conda environment named **`nlp`** (per
`specification.md`). To create it from scratch:

```bash
# 1. Create the conda env (Python 3.x, e.g. 3.11)
conda create -n nlp python=3.11 -y

# 2. Activate it and install the Python dependencies (see requirements.txt)
conda activate nlp
pip install -r requirements.txt

# 3. Download the spaCy English model used by the pipeline
python -m spacy download en_core_web_sm

# 4. Verify it all works
python -c "import spacy, en_core_web_sm; print(spacy.__version__)"
```

If the env already exists, just activate it (steps 2–4).

### Running the commands

The `baseline` package must be importable, so commands are launched from the
parent directory `internship_prompt_compressor/` — either after `conda activate
nlp`, or via `conda run -n nlp` without activating:

### From the parent directory (recommended)

```bash
cd internship_prompt_compressor

# Compress inline text
conda run -n nlp python -m baseline compress "Alice bought two apples and three pears from Costco, because she needed them for the recipe."

# With a statistics report
conda run -n nlp python -m baseline compress "text..." --report

# Read text from a file
conda run -n nlp python -m baseline compress prompts.txt --file

# Read text from stdin
echo "some prompt text" | conda run -n nlp python -m baseline compress -

# Decompress a previously compressed string
conda run -n nlp python -m baseline decompress "A bought 2 apples & 3 pears from B, ∵ she needed them for the recipe."
```

### From inside `/baseline` itself

Plain `python -m baseline` will **not** work from here (the parent directory
holds the package). Point `PYTHONPATH` at the parent:

```bash
cd internship_prompt_compressor/baseline

conda run -n nlp env PYTHONPATH=.. python -m baseline compress "first test"        # → 1st test
conda run -n nlp env PYTHONPATH=.. python -m baseline compress file.txt --file --report
conda run -n nlp env PYTHONPATH=.. python -m baseline decompress "..."
```

### Command reference

```
python -m baseline {compress,decompress} [INPUT] [options]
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

### Report fields

| field             | meaning                                              |
|-------------------|------------------------------------------------------|
| `tokens`          | spaCy token / word counts                            |
| `encoded nouns`   | proper nouns encoded, out of total nouns+proper nouns |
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
| `cli.py`       | argparse front-end (`compress` / `decompress` subcommands)  |
| `__main__.py`  | makes `python -m baseline` work                              |
| `requirements.txt` | pip dependencies (`spacy>=3.7`)                          |
| `README.md`    | this manual                                                |
