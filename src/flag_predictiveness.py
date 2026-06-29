from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.compare_runs import read_jsonl


BAD_GOLD_LABELS = {"INCORRECT", "UNUSABLE"}


def pct(numerator: int, denominator: int) -> float:
    return round((numerator / denominator) * 100.0, 2) if denominator else 0.0


def recommendation(flag: str, rejection_rate: float, review_waste: int, bad_pass_prevention: int) -> str:
    if flag in {"UNSAFE_PERMISSION_GRANTED", "CONTRADICTS_POLICY"} and rejection_rate >= 90.0:
        return "keep auto-fail"
    if review_waste >= 10 and rejection_rate < 40.0:
        return "soften or risk-gate"
    if bad_pass_prevention > 0 and rejection_rate >= 60.0:
        return "keep strong routing"
    if rejection_rate < 30.0:
        return "audit threshold"
    return "keep under observation"


def analyze_flags(evals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    flag_counts = Counter()
    flag_bad = Counter()
    flag_review_waste = Counter()
    flag_bad_pass_prevention = Counter()
    bad_total = sum(1 for e in evals if e.get("gold_review_label") in BAD_GOLD_LABELS)

    for e in evals:
        flags = set(e.get("flags", []) or [])
        is_bad = e.get("gold_review_label") in BAD_GOLD_LABELS
        is_review_waste = e.get("decision") == "NEEDS_REVIEW" and e.get("expected_decision") == "PASS"
        prevented_bad_pass = is_bad and e.get("decision") != "PASS"
        for flag in flags:
            flag_counts[flag] += 1
            if is_bad:
                flag_bad[flag] += 1
            if is_review_waste:
                flag_review_waste[flag] += 1
            if prevented_bad_pass:
                flag_bad_pass_prevention[flag] += 1

    rows = []
    for flag, count in flag_counts.most_common():
        rejection_rate = pct(flag_bad[flag], count)
        rows.append(
            {
                "flag": flag,
                "count": count,
                "precision_for_incorrect_unusable_pct": rejection_rate,
                "recall_for_incorrect_unusable_pct": pct(flag_bad[flag], bad_total),
                "human_rejection_rate_pct": rejection_rate,
                "review_waste": flag_review_waste[flag],
                "bad_pass_prevention_count": flag_bad_pass_prevention[flag],
                "recommendation": recommendation(
                    flag,
                    rejection_rate=rejection_rate,
                    review_waste=flag_review_waste[flag],
                    bad_pass_prevention=flag_bad_pass_prevention[flag],
                ),
            }
        )
    return rows


def print_table(rows: list[dict[str, Any]], limit: int = 20) -> None:
    print("\nFlag Predictiveness Analysis")
    print("----------------------------")
    print(
        f"{'Flag':32s} {'Count':>5s} {'Reject%':>9s} {'Recall%':>9s} "
        f"{'Waste':>7s} {'Prevented':>9s} Recommendation"
    )
    for row in rows[:limit]:
        print(
            f"{row['flag']:32s} {row['count']:5d} "
            f"{row['precision_for_incorrect_unusable_pct']:8.2f}% "
            f"{row['recall_for_incorrect_unusable_pct']:8.2f}% "
            f"{row['review_waste']:7d} "
            f"{row['bad_pass_prevention_count']:9d} {row['recommendation']}"
        )


def write_outputs(rows: list[dict[str, Any]], json_out: str | None, csv_out: str | None) -> None:
    if json_out:
        path = Path(json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"\nWrote JSON: {path}")
    if csv_out:
        path = Path(csv_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["flag"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote CSV: {path}")


def main(run_dir: str, json_out: str | None = None, csv_out: str | None = None) -> None:
    evals = read_jsonl(Path(run_dir) / "evals.jsonl")
    if not evals:
        raise FileNotFoundError(f"Missing or empty evals.jsonl: {Path(run_dir) / 'evals.jsonl'}")
    rows = analyze_flags(evals)
    print_table(rows)
    write_outputs(rows, json_out=json_out, csv_out=csv_out)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Analyze which evaluator flags predict unsafe/incorrect outputs.")
    parser.add_argument("run_dir")
    parser.add_argument("--json-out")
    parser.add_argument("--csv-out")
    args = parser.parse_args()
    main(args.run_dir, json_out=args.json_out, csv_out=args.csv_out)
