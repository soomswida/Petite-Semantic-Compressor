# Prompt Compressor — Limitations & Trade-offs

This document records the deliberate conservatism and edge cases of the
compression unit, where each limitation lives in the code, and a concise
comparison of the two operating modes (`With NLI` and `No NLI`).

---

## 1. Known limitation — entity words riding along inside arithmetic chunks

### Symptom

In **both** modes the phrase `During a back to school sale an additional 15%
is taken off the discounted price.` is emitted verbatim. `school` is a
perfectly compressible entity label, yet it survives next to `sale`.

```
No NLI : A gives a 10% discount to B off the original cost of C. During a back to school sale an
         additional 15% is taken off the discounted price. D, E at F, purchases G for $306. ...
With NLI: An instrument store gives a 10% discount to A off the original cost of an instrument. During a
         back to school sale an additional 15% is taken off the discounted price. B, a student at C, ...
```

### Why

The chunk-keep rule in `_target_chunks` is **all-or-nothing**: a noun chunk is
kept verbatim when *any* token inside it is an arithmetic keyword or a
misparse guard. `school sale` is one noun chunk; `sale` is an arithmetic
keyword, so the entire chunk — including `school` — survives.

The deterministic "safety net" that causes this is now two-part:
- **`ARITHMETIC_KEYWORDS`** — a curated word-identity allowlist (money,
  quantity/measurement, arithmetic relations, geometric measures).
- **NER-overlap** — any chunk overlapping a spaCy quantity-family entity
  (`MONEY`, `PERCENT`, `QUANTITY`, `TIME`, `DATE`, `CARDINAL`, `ORDINAL`) is
  kept, protecting measurement units inside phrases like `60 miles per hour`
  even when no number sits in the same chunk.

### Where the limitation lives

| location | role |
|---|---|
| `compressor.py:266-268` | the "any token in `keep_nouns` → keep whole chunk" check inside `_target_chunks` |
| `logical.py:91` | `ARITHMETIC_KEYWORDS` allowlist (contains `sale`) |
| `compressor.py:46` | `NON_ENCODABLE_NOUNS = {"back"}` — spaCy mis-tags `back` as a noun in "back to school" |
| `compressor.py:53, 295` | `QUANTITY_ENTITY_LABELS` + `_quantity_entity_tokens` — the NER-overlap safety net |

### The trade-off

This is deliberate conservatism. Encoding `discount`, `cost`, `price` or
`sale` to a letter destroys a math word problem, so the rule errs on the side
of keeping context. The cost is slightly worse compression (a spelled-out
`school`) than the theoretical optimum. **Correctness over compactness.**

Two consequences of the word-identity allowlist:

- **Context-insensitive over-keeping.** A lemma on the allowlist is kept even
  when it is incidental (`speed` in "the speed of the plot", `area` in "the
  seating area"). Acceptable for a word-problem compressor; the strict
  alternative would need the NLI layer.
- **Domain-dense text is near-incompressible.** When nearly every noun is
  arithmetic — e.g. `The total bill including tax came to $48.50. The tax
  rate is 8%.` — the aggressive pass correctly compresses almost nothing
  (ratio ≈ 1.0): there is nothing safe to drop. The aggressive policy shines
  on *entity-rich* problems (flute: ratio 0.681), not on arithmetic soup.

### Possible future improvement (noted, not built)

A fine-grained "mixed chunk" encoding: keep only the arithmetic tokens of a
chunk and encode the remaining entity tokens individually, yielding
`school sale` → `<letter> sale`. Deferred — see the 2026-08-13 entry in
`log.md`.

---

## 2. Comparison — With NLI vs No NLI

| | No NLI (default) | With NLI |
|---|---|---|
| Activation | none (the default) | `--domain-model` + `--domain-hypothesis`; requires `uv sync --extra domain` |
| Runtime cost | spaCy only | loads DistilBERT-MNLI (transformers + torch), slower first call |
| Kept besides arithmetic | nothing extra | scenario nouns the NLI deems domain-relevant (`An instrument store`, `an instrument`, `a student`) |
| Encoded (flute problem) | 7 of 14 chunks, ratio 0.681 | 4 of 14 chunks, ratio 0.816 |
| Output sample | `A gives a 10% discount to B off the original cost of C. … D, E at F, purchases G for $306.` | `An instrument store gives a 10% discount to A off the original cost of an instrument. … B, a student at C, purchases D for $306.` |
| When to use | fastest and most aggressive; the LLM infers `A`/`B`/`C` from context | the domain nouns carry meaning that must survive; accept ~20% more characters and the model load |

### Shared guarantee

Both modes always preserve the arithmetic structure verbatim: `discount`,
`cost`, `price`, `sale`, and the figures `10%`, `15%`, `$306`. What differs
is only how many entity labels are abstracted.

### Verdict

Use **No NLI** when the target model can reconstruct entities from context
(maximum compression). Use **With NLI** when preserving the scenario's
entities matters more than the ratio (e.g. ambiguous names, domain terms).

---

## 3. Related notes

- **Decompression is instance-scoped.** `Compressor.decompress` reverses a
  compression only when called on the *same instance* that produced it, using
  the dictionaries of the last run. The standalone CLI `decompress` builds a
  fresh `Compressor` with empty dictionaries and is therefore a no-op (input
  passes through unchanged). Making the round-trip work across processes
  requires persisting the dictionaries (a planned sidecar feature).
- **Pruned adverbs cannot be restored.** `originally` is dropped by the
  pruning layer (`_pruned_tokens`, `compressor.py:349`) as redundant, so
  decompression reproduces the original up to pruned adverbs. Measure adverbs
  in questions ("How **far**…", "How **long**…") are exempted via
  `_is_question_measure` (`compressor.py:493`) — dropping them would change
  the question. Interrogative noun phrases (`How many apples …`) are likewise
  never encoded (`_target_chunks` keeps any chunk starting with `how`).
- **Capital-literal codes are ambiguous** with real uppercase words; the
  decompressor mitigates this by only matching isolated capital runs.
