# Experiment Analysis — Why Some Questions Barely Compress in Either Mode

- **Experiment:** 100-question high-school mathematics benchmark, both modes
  (`No NLI` and `With NLI`), compression ratio = compressed chars / original
  chars (lower is better).
- **Data source:** the 2026-08-13 benchmark run (results in `report.md`).
- **Question:** what do the cases with ratio ≈ 1.000 in *both* modes have in
  common, and what is the most probable root cause?

---

## 1. The data

Seven questions hit **1.000 in both modes** (nothing compressible at all):

| # | ratio (both) | text (abridged) |
|---|---:|---|
| q18 | 1.000 | If a $120 item is discounted by $36, what is the discount percentage? |
| q52 | 1.000 | Solve for x: 3x + 7 = 22. |
| q60 | 1.000 | Solve for x: 5x - 2x + 7 = 31. |
| q66 | 1.000 | The average of 4 numbers is 9. What is their sum? |
| q76 | 1.000 | Divide 60 in the ratio 2:3. |
| q82 | 1.000 | If 5 pens cost $7, how much do 8 pens cost? |
| q83 | 1.000 | The ratio of a rectangle's length to its width is 5:3. … |

Every noun chunk in them trips a **deterministic** keep-rule, so neither the
allowlist pass nor the NLI layer is left with a single candidate to encode.

---

## 2. Two distinct clusters

### Cluster A — content questions with zero "safe" chunks (q18, q66, q76, q82, q83)

`_target_chunks` (`src/baseline/compressor.py:230`) only encodes a noun chunk that passes
*all* of: number-free, non-pronoun, not an arithmetic keyword, not a
quantity-family NER span. On these questions every chunk fails at least one:

| question | chunk | kept because |
|---|---|---|
| q18 | `a $120 item` | contains `$`/digit → NUM/SYM/PRON rule |
| q18 | `the discount percentage` | `discount` ∈ `ARITHMETIC_KEYWORDS` |
| q66 | `The average` | `average` ∈ allowlist |
| q66 | `4 numbers` | digit + `CARDINAL` NER span |
| q66 | `their sum` | `sum` ∈ allowlist + pronoun |
| q76 | `the ratio` | `ratio` ∈ allowlist |
| q82 | `5 pens` / `8 pens` | digit in chunk + `CARDINAL`/`MONEY` NER |
| q83 | `ratio`, `length`, `width` | all in `ARITHMETIC_KEYWORDS` |
| q83 | `9 centimeters` | digit + `QUANTITY` NER span |

These are number-dense, arithmetic-vocabulary questions. The pipeline only
generates headroom when a problem embeds **non-mathematical object nouns**
(`instrument`, `store`, `Julie`, `apple`); the safety nets deliberately kill
every candidate here.

### Cluster B — bare equations (q52, q60)

`Solve for x: 3x + 7 = 22.` The only noun chunk is `x` (spaCy tags it `PROPN`),
which *is* encoded — but `x → A` is a 1:1 character swap, so the ratio stays
1.000. There is no other encodable vocabulary: verbs (`Solve`, `Divide`) are
never encodable because the pipeline only encodes **noun chunks**.

---

## 3. Most probable single reason

The aggressive pass is, by design, limited to **number-free, non-arithmetic,
non-quantity nouns**. High-school math problems are almost entirely numbers +
arithmetic vocabulary + quantity entities, so the "safe to encode" set is
approximately empty. Compression only materializes where a problem carries
removable *object* vocabulary — and these seven questions do not.

This is the intended trade-off, not a bug: encoding `discount` / `ratio` /
`average` to a letter would destroy the question. `pens` in q82 is the only
theoretically-encodable noun, and it is protected because it sits inside a
quantity phrase (`5 pens`).

---

## 4. Optional follow-ups (noted, not implemented)

1. **Real headroom — narrow the CARDINAL NER rule to units.** Let the *object*
   noun of a `NUM + noun` phrase encode while the digit survives
   (`5 pens` / `8 pens` → `5 A` / `8 A`). Rescues q82 and similar
   quantity-phrase questions.
2. **Diagnostics — per-reason keep counts.** Report how many chunks each
   keep-rule (KW / NER / NUM / pronoun / how) preserved, so "why zero
   compression" is visible per question.
3. **Accept as-is.** This is the intended safety behavior; see `report.md`.
