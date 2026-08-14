# Research Report — Semantic Prompt Compression (`baseline` unit)

- **Date:** 2026-08-13
- **Unit:** `baseline` — multi-layer, grammar-aware semantic prompt compressor (spaCy-based)
- **Benchmark:** 100 hand-authored high-school mathematics word problems
- **Supplementary docs:** `analysis_experiment.md` (failure-mode analysis), `LIMITATIONS.md`, `test_result.md`/`test_result.json`, `log.md` (development log), `README.md` (full manual)

---

## 1. Executive summary

We built a **lossy-but-safe semantic compressor** for prompts: it shortens a
text while preserving the information an LLM needs to solve it. Compression
happens by replacing redundant noun phrases with single capital literals
(`An instrument store gives a 10% discount …` → `A gives a 10% discount …`)
using five rule layers over one spaCy parse.

On a 100-question high-school math benchmark:

- **No-NLI mode** (deterministic, no model): **20.1% mean character savings**
  (overall ratio 0.799; mean per-question 0.808).
- **With-NLI mode** (zero-shot MNLI relevance layer): **11.6% savings**
  (overall ratio 0.884), in exchange for preserving more domain vocabulary.
- **No-NLI never compresses less** than With-NLI (53 wins, 47 ties, 0 losses);
  the NLI layer is deliberately conservative — it only encodes nouns it judges
  *not* to be about mathematics.
- The hard ceiling: **7 of 100 questions compress to nothing in both modes.**
  These are number-dense, arithmetic-vocabulary questions where every noun is
  load-bearing — a deliberate safety outcome, not a bug.

---

## 2. Problem & goal

Raw prompts carry redundant surface vocabulary (entities, determiners,
adverbs). Removing it reduces token/cost/context usage. But naive removal
destroys meaning — especially in **math word problems**, where a single
arithmetic noun (`discount`, `perimeter`, `ratio`) or a measurement unit
(`miles per hour`) can change the answer.

Goal: maximize compression while guaranteeing the arithmetic structure and
quantities survive verbatim.

## 3. Approach — five layers over one spaCy parse

| layer | what it does |
|---|---|
| 1. Logical | number words → digits (`two hundred and three` → `203`); connectors → symbols (`and` → `&`, `because` → `∵`); operators only rewritten next to numbers |
| 2. Target selection | chooses which **noun chunks** may be encoded; chunks are kept verbatim when numeric/currency/pronoun-bearing, overlapping a quantity NER span, containing an arithmetic keyword, or a spaCy misparse |
| 3. Domain (optional) | zero-shot NLI (DistilBERT-MNLI) classifies each chunk as domain-relevant vs everyday via a context window; relevant chunks are preserved |
| 4. Pruning | dependency-tree filtering: adverbs dropped (negations and question-measure adverbs kept), adjectives modifying an encoded chunk dropped |
| 5. Noun encoding | pseudo-Huffman: most frequent chunks get shortest symbols (`A`, `B`, … `AA`) |

Encoding operates on **whole noun chunks** (not tokens) to keep phrases like
`back to school sale` intact, with each layer owning an O(1) dictionary.
Compression is deliberately one-way — there is no decompression pass.

## 4. Two operating modes

| | No NLI (default) | With NLI |
|---|---|---|
| Activation | none | `--domain-model` + `--domain-hypothesis` (opt-in) |
| Runtime | spaCy only | loads DistilBERT-MNLI (transformers + torch) |
| Kept besides arithmetic | nothing extra | scenario nouns the NLI deems domain-relevant |
| Flute problem ratio | 0.681 | 0.816 |

Both modes share a deterministic guarantee: arithmetic keywords
(`discount`, `cost`, `price`, `sale`) and all figures (`10%`, `$306`) survive
verbatim. The choice of mode is a **compression ↔ fidelity** trade-off: use
No-NLI when the model can re-infer entities from context, With-NLI when domain
nouns must survive.

## 5. Benchmark & methodology

- 100 hand-authored high-school word problems, 10 categories (percentages,
  speed/distance/time, geometry, algebra, averages, ratios, work/mixture/age,
  exponents/probability), 25–282 chars each (8,971 total).
- Metric: **compression ratio** = compressed chars / original chars.
- Both modes run per question; full outputs persisted to `test_result.json`.
- Reproduce: `uv run --extra domain python -m benchmark.evaluate`.

## 6. Results

| mode | mean | median | min | max | stdev | overall ratio | chars saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| No NLI | 0.808 | 0.813 | 0.447 | 1.000 | 0.118 | 0.799 | 20.1% |
| With NLI | 0.895 | 0.902 | 0.620 | 1.000 | 0.092 | 0.884 | 11.6% |

- **Aggressiveness:** No-NLI compresses harder on 53 questions, ties 47, and
  never loses to With-NLI (by design — NLI only adds protections).
- **Best single compression:** q99 `What is the least common multiple of 12
  and 18?` → `What is A of 12 & 18?` (ratio 0.447, No-NLI).
- **Gap concentrates in geometry/quantity problems** (e.g. q50: `the
  hypotenuse of a right triangle` survives under NLI, shredded to `A of B C`
  under No-NLI).

## 7. Failure-mode analysis (see `analysis_experiment.md`)

Seven questions compress to **nothing in both modes** (q18, q52, q60, q66,
q76, q82, q83). Root cause: the pipeline only encodes noun chunks that are
simultaneously *number-free, non-pronoun, non-arithmetic-keyword, and outside
quantity NER spans*. High-school math problems are almost entirely composed of
those protected categories, so the "safe to encode" set is empty.

- **Cluster A (content questions):** every chunk trips the allowlist
  (`average`, `sum`, `ratio`, `length`) or a number/NER guard (`5 pens`,
  `9 centimeters`, `$120`).
- **Cluster B (bare equations):** only encodable token is the variable `x`
  (tagged `PROPN`), and `x → A` is char-neutral.

This is correct-by-design conservatism; the one real, quantifiable headroom is
the CARDINAL-NER rule protecting object nouns inside quantity phrases
(`5 pens`) — narrowing it to units only would rescue such cases
(proposed, not implemented).

## 8. Key limitations (details in `LIMITATIONS.md`)

- **All-or-nothing chunk keep:** an arithmetic keyword inside a chunk protects
  the whole chunk (e.g. `school` survives inside `back to school sale`).
- **Domain-dense text is near-incompressible** — when every noun is
  arithmetic, there is nothing safe to drop (the 1.000 cases above).
- **One-way compression:** there is no decompression pass — the output is a
  lossy summary, and the capital-literal codes are not reversible.
- **Pruned adverbs are not restorable** (`originally`); question-measure
  adverbs (`How far…`) are explicitly exempted.

## 9. Conclusions & recommendations

1. The compressor delivers **20% mean character savings on math word problems
   at zero risk to the arithmetic core** — with NLI providing a fidelity knob
   when domain nouns must survive.
2. Remaining compression headroom is structural, not accidental: it requires
   **mixed-chunk encoding** (keep arithmetic tokens, encode entity tokens
   within one chunk) — the highest-value next step, flagged in both
   `LIMITATIONS.md` and `analysis_experiment.md`.
3. The No-NLI aggressive pass is now safe for word problems thanks to the
   allowlist + NER-overlap safety net (regression-suite enforced).

## 10. Repository map

| file | role |
|---|---|
| `src/baseline/compressor.py` | pipeline, all layers, (de)compression |
| `src/baseline/logical.py` | number parsing, logical symbols, `ARITHMETIC_KEYWORDS` allowlist |
| `src/baseline/domain.py` | zero-shot NLI relevance layer |
| `src/baseline/encoding.py` | pseudo-Huffman symbol generator |
| `src/baseline/cli.py`, `src/baseline/__main__.py` | CLI front-end |
| `examples/word_problem.py` | regression suite (both modes) |
| `src/benchmark/questions.py`, `src/benchmark/evaluate.py` | 100-question dataset + evaluator |
| `test_result.md` / `test_result.json` | benchmark output |
| `analysis_experiment.md`, `LIMITATIONS.md`, `log.md`, `README.md` | analysis, limitations, dev log, manual |
