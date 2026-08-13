# Benchmark Results: No-NLI vs With-NLI

- **Date:** 2026-08-13
- **Questions:** 100 high-school mathematics word problems
- **No-NLI mode:** deterministic rule-based pass (`ARITHMETIC_KEYWORDS` allowlist + NER overlap), no domain layer
- **With-NLI mode:** `typeform/distilbert-base-uncased-mnli` zero-shot NLI classifier, hypothesis `"mathematics"`
- **Metric:** compression ratio = compressed chars / original chars (lower is better)

Raw per-question outputs are in `test_result.json`.

## Aggregate statistics

| mode | # | mean | median | min | max | stdev | overall ratio | saved |
|---|---:|--:|--:|--:|--:|--:|--:|--:|
| No-NLI | 100 | 0.8078 | 0.8129 | 0.4468 | 1.0000 | 0.1184 | 0.7991 | 20.1% |
| With-NLI | 100 | 0.8954 | 0.9015 | 0.6204 | 1.0000 | 0.0922 | 0.8844 | 11.6% |

- Total original chars: 8971
- Total compressed chars: 7169 (No-NLI) / 7934 (With-NLI)
- No-NLI is more aggressive on **53** questions, With-NLI on **0**, ties on **47**.

## Extremes

| | No-NLI | With-NLI |
|---|---|---|
| most compressed | q99: 0.447 | q14: 0.620 |
| least compressed | q18: 1.000 | q4: 1.000 |

## Per-question results

| # | chars | No-NLI ratio | With-NLI ratio | more aggressive |
|---:|------:|-------------:|---------------:|-----------------|
| 1 | 282 | 0.681 | 0.816 | No-NLI |
| 2 | 134 | 0.851 | 0.903 | No-NLI |
| 3 | 126 | 0.849 | 0.849 | tie |
| 4 | 89 | 0.753 | 1.000 | No-NLI |
| 5 | 72 | 0.889 | 0.889 | tie |
| 6 | 69 | 0.797 | 0.884 | No-NLI |
| 7 | 96 | 0.760 | 0.906 | No-NLI |
| 8 | 130 | 0.892 | 0.892 | tie |
| 9 | 93 | 0.828 | 0.828 | tie |
| 10 | 97 | 0.928 | 1.000 | No-NLI |
| 11 | 98 | 0.929 | 0.929 | tie |
| 12 | 85 | 0.871 | 0.871 | tie |
| 13 | 99 | 0.869 | 0.909 | No-NLI |
| 14 | 108 | 0.620 | 0.620 | tie |
| 15 | 78 | 0.936 | 0.936 | tie |
| 16 | 108 | 0.806 | 0.898 | No-NLI |
| 17 | 95 | 0.768 | 1.000 | No-NLI |
| 18 | 69 | 1.000 | 1.000 | tie |
| 19 | 91 | 0.747 | 0.747 | tie |
| 20 | 101 | 0.752 | 0.802 | No-NLI |
| 21 | 91 | 0.956 | 0.956 | tie |
| 22 | 107 | 0.851 | 0.906 | No-NLI |
| 23 | 83 | 0.819 | 0.819 | tie |
| 24 | 145 | 0.848 | 0.869 | No-NLI |
| 25 | 74 | 0.919 | 1.000 | No-NLI |
| 26 | 82 | 0.805 | 0.805 | tie |
| 27 | 126 | 0.738 | 0.738 | tie |
| 28 | 89 | 0.764 | 0.843 | No-NLI |
| 29 | 74 | 0.851 | 0.851 | tie |
| 30 | 120 | 0.883 | 0.883 | tie |
| 31 | 102 | 0.726 | 0.726 | tie |
| 32 | 151 | 0.629 | 0.729 | No-NLI |
| 33 | 86 | 0.767 | 0.767 | tie |
| 34 | 74 | 0.838 | 1.000 | No-NLI |
| 35 | 110 | 0.864 | 0.864 | tie |
| 36 | 115 | 0.774 | 0.965 | No-NLI |
| 37 | 78 | 0.897 | 1.000 | No-NLI |
| 38 | 99 | 0.889 | 0.980 | No-NLI |
| 39 | 75 | 0.720 | 0.720 | tie |
| 40 | 73 | 0.904 | 0.973 | No-NLI |
| 41 | 109 | 0.890 | 0.982 | No-NLI |
| 42 | 84 | 0.726 | 0.929 | No-NLI |
| 43 | 56 | 0.875 | 1.000 | No-NLI |
| 44 | 87 | 0.908 | 1.000 | No-NLI |
| 45 | 106 | 0.830 | 0.962 | No-NLI |
| 46 | 100 | 0.620 | 0.960 | No-NLI |
| 47 | 76 | 0.895 | 1.000 | No-NLI |
| 48 | 98 | 0.816 | 0.898 | No-NLI |
| 49 | 82 | 0.744 | 0.976 | No-NLI |
| 50 | 81 | 0.518 | 0.975 | No-NLI |
| 51 | 51 | 0.961 | 0.961 | tie |
| 52 | 25 | 1.000 | 1.000 | tie |
| 53 | 67 | 0.776 | 0.940 | No-NLI |
| 54 | 52 | 0.692 | 1.000 | No-NLI |
| 55 | 56 | 0.607 | 0.893 | No-NLI |
| 56 | 39 | 0.667 | 0.667 | tie |
| 57 | 56 | 0.679 | 0.964 | No-NLI |
| 58 | 39 | 0.769 | 0.769 | tie |
| 59 | 62 | 0.726 | 0.871 | No-NLI |
| 60 | 30 | 1.000 | 1.000 | tie |
| 61 | 70 | 0.743 | 0.971 | No-NLI |
| 62 | 33 | 0.849 | 0.849 | tie |
| 63 | 47 | 0.957 | 0.957 | tie |
| 64 | 45 | 0.889 | 0.889 | tie |
| 65 | 97 | 0.804 | 0.979 | No-NLI |
| 66 | 49 | 1.000 | 1.000 | tie |
| 67 | 68 | 0.971 | 0.971 | tie |
| 68 | 100 | 0.900 | 0.900 | tie |
| 69 | 79 | 0.658 | 1.000 | No-NLI |
| 70 | 103 | 0.777 | 0.952 | No-NLI |
| 71 | 124 | 0.984 | 0.984 | tie |
| 72 | 150 | 0.820 | 0.840 | No-NLI |
| 73 | 54 | 0.963 | 0.963 | tie |
| 74 | 112 | 0.875 | 0.875 | tie |
| 75 | 81 | 0.679 | 0.975 | No-NLI |
| 76 | 27 | 1.000 | 1.000 | tie |
| 77 | 106 | 0.802 | 0.840 | No-NLI |
| 78 | 100 | 0.790 | 0.790 | tie |
| 79 | 77 | 0.935 | 0.935 | tie |
| 80 | 118 | 0.797 | 0.932 | No-NLI |
| 81 | 85 | 0.882 | 0.882 | tie |
| 82 | 43 | 1.000 | 1.000 | tie |
| 83 | 105 | 1.000 | 1.000 | tie |
| 84 | 94 | 0.894 | 0.894 | tie |
| 85 | 103 | 0.786 | 0.786 | tie |
| 86 | 139 | 0.719 | 0.784 | No-NLI |
| 87 | 89 | 0.764 | 0.764 | tie |
| 88 | 114 | 0.833 | 0.860 | No-NLI |
| 89 | 130 | 0.761 | 0.761 | tie |
| 90 | 174 | 0.753 | 0.862 | No-NLI |
| 91 | 113 | 0.761 | 0.761 | tie |
| 92 | 111 | 0.604 | 0.865 | No-NLI |
| 93 | 117 | 0.641 | 0.752 | No-NLI |
| 94 | 146 | 0.630 | 0.938 | No-NLI |
| 95 | 89 | 0.674 | 0.674 | tie |
| 96 | 47 | 0.851 | 0.851 | tie |
| 97 | 31 | 0.548 | 1.000 | No-NLI |
| 98 | 82 | 0.561 | 0.854 | No-NLI |
| 99 | 47 | 0.447 | 0.830 | No-NLI |
| 100 | 42 | 0.809 | 1.000 | No-NLI |

## Interpretation

- **No-NLI is strictly more aggressive.** It compresses harder on 53 of 100 questions and never loses to the NLI mode (47 ties, 0 wins). Overall it saves 20.1% of characters vs 11.6% for With-NLI.
- **The gap is by design.** The NLI layer acts as a safety net: it only encodes chunks it judges *not* relevant to mathematics, so with the hypothesis `"mathematics"` most nouns on math questions are kept intact (e.g. q50: `the hypotenuse of a right triangle` survives in NLI mode but is shredded to `A of B C` in No-NLI mode).
- **No-NLI wins biggest where the answer depends on entities NLI protects.** Largest gaps are in geometry (q36, q42, q45-q50) and word-problem quantities (q4, q69, q92-q94, q98) where NLI keeps the domain vocabulary.
- **Neither mode can touch the arithmetic core.** Ratios hit 1.000 in both modes on the shortest, most equation-dense questions (q18, q52, q60, q66, q76, q82, q83): when every noun is arithmetically load-bearing there is nothing safe to encode.
- **Best single question:** q99 `What is the least common multiple of 12 and 18?` compresses to `What is A of 12 & 18?` (ratio 0.447) in No-NLI mode.
