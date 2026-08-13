"""Evaluate compression ratio of No-NLI vs With-NLI modes on the benchmark.

Writes the aggregate and per-question results to test_result.md in the
repo root, and the raw rows to test_result.json for reproducibility.

Usage:
    uv run --extra domain python -m benchmark.evaluate
"""

from __future__ import annotations

import json
import statistics

from baseline.compressor import Compressor

from .questions import QUESTIONS

MARKDOWN_PATH = "test_result.md"
JSON_PATH = "test_result.json"
DOMAIN_MODEL = "typeform/distilbert-base-uncased-mnli"
DOMAIN_HYPOTHESIS = "mathematics"


def _fmt(rows: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(rows),
        "median": statistics.median(rows),
        "min": min(rows),
        "max": max(rows),
        "stdev": statistics.pstdev(rows) if len(rows) > 1 else 0.0,
    }


def _pct(x: float) -> str:
    return f"{100 * (1 - x):.1f}%"


def main() -> int:
    no = Compressor()
    nli = Compressor(domain_model=DOMAIN_MODEL, domain_hypothesis=DOMAIN_HYPOTHESIS)

    rows: list[dict] = []
    for i, q in enumerate(QUESTIONS, 1):
        out_no = no.compress(q)
        ratio_no = no._stats["ratio"]
        out_nli = nli.compress(q)
        ratio_nli = nli._stats["ratio"]
        rows.append({
            "id": i,
            "chars": len(q),
            "no_ratio": round(ratio_no, 4),
            "nli_ratio": round(ratio_nli, 4),
            "no_out": out_no,
            "nli_out": out_nli,
        })
        if i % 10 == 0 or i == len(QUESTIONS):
            print(f"  [{i}/{len(QUESTIONS)}] q{i}: no={ratio_no:.3f} nli={ratio_nli:.3f}")

    with open(JSON_PATH, "w") as fh:
        json.dump(rows, fh, indent=2)

    ratios_no = [r["no_ratio"] for r in rows]
    ratios_nli = [r["nli_ratio"] for r in rows]
    total_chars = sum(r["chars"] for r in rows)
    total_out_no = sum(r["no_ratio"] * r["chars"] for r in rows)
    total_out_nli = sum(r["nli_ratio"] * r["chars"] for r in rows)

    diffs = [n - o for o, n in zip(ratios_no, ratios_nli)]
    nli_more_aggressive = sum(1 for d in diffs if d < -1e-9)
    no_more_aggressive = sum(1 for d in diffs if d > 1e-9)
    equal = len(diffs) - nli_more_aggressive - no_more_aggressive

    best_no = min(rows, key=lambda r: r["no_ratio"])
    best_nli = min(rows, key=lambda r: r["nli_ratio"])
    worst_no = max(rows, key=lambda r: r["no_ratio"])
    worst_nli = max(rows, key=lambda r: r["nli_ratio"])

    def row_table():
        lines = [
            "| # | chars | No-NLI ratio | With-NLI ratio | more aggressive |",
            "|---:|------:|-------------:|---------------:|-----------------|",
        ]
        for r in rows:
            more = (
                "No-NLI" if r["no_ratio"] < r["nli_ratio"] - 1e-9
                else "With-NLI" if r["nli_ratio"] < r["no_ratio"] - 1e-9
                else "tie"
            )
            lines.append(
                f"| {r['id']} | {r['chars']} | {r['no_ratio']:.3f} | {r['nli_ratio']:.3f} | {more} |"
            )
        return "\n".join(lines)

    def stat_table(name: str, rows_sel: list[float], total_out: float):
        s = _fmt(rows_sel)
        return (
            f"| {name} | {len(rows_sel)} | {s['mean']:.4f} | {s['median']:.4f} | "
            f"{s['min']:.4f} | {s['max']:.4f} | {s['stdev']:.4f} | "
            f"{total_out / total_chars:.4f} | {_pct(total_out / total_chars)} |"
        )

    md = f"""# Benchmark Results: No-NLI vs With-NLI

- **Date:** 2026-08-13
- **Questions:** {len(QUESTIONS)} high-school mathematics word problems
- **No-NLI mode:** deterministic rule-based pass (`ARITHMETIC_KEYWORDS` allowlist + NER overlap), no domain layer
- **With-NLI mode:** `{DOMAIN_MODEL}` zero-shot NLI classifier, hypothesis `"{DOMAIN_HYPOTHESIS}"`
- **Metric:** compression ratio = compressed chars / original chars (lower is better)

Raw per-question outputs are in `test_result.json`.

## Aggregate statistics

| mode | # | mean | median | min | max | stdev | overall ratio | saved |
|---|---:|--:|--:|--:|--:|--:|--:|--:|
{stat_table("No-NLI", ratios_no, total_out_no)}
{stat_table("With-NLI", ratios_nli, total_out_nli)}

- Total original chars: {total_chars}
- Total compressed chars: {total_out_no:.0f} (No-NLI) / {total_out_nli:.0f} (With-NLI)
- No-NLI is more aggressive on **{no_more_aggressive}** questions, With-NLI on **{nli_more_aggressive}**, ties on **{equal}**.

## Extremes

| | No-NLI | With-NLI |
|---|---|---|
| most compressed | q{best_no['id']}: {best_no['no_ratio']:.3f} | q{best_nli['id']}: {best_nli['nli_ratio']:.3f} |
| least compressed | q{worst_no['id']}: {worst_no['no_ratio']:.3f} | q{worst_nli['id']}: {worst_nli['nli_ratio']:.3f} |

## Per-question results

{row_table()}
"""

    with open(MARKDOWN_PATH, "w") as fh:
        fh.write(md)

    print(f"\nwrote {MARKDOWN_PATH} and {JSON_PATH}")
    print(f"overall No-NLI ratio={total_out_no / total_chars:.4f} "
          f"(saves {_pct(total_out_no / total_chars)})")
    print(f"overall With-NLI ratio={total_out_nli / total_chars:.4f} "
          f"(saves {_pct(total_out_nli / total_chars)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
