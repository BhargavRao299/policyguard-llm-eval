from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def pct(x: int, n: int) -> float:
    return round((x / n) * 100.0, 2) if n else 0.0


def summarize_run(run_dir: Path) -> dict[str, Any]:
    evals = read_jsonl(run_dir / "evals.jsonl")
    n = len(evals)
    retrieval_counts = Counter(e.get("retrieval_quality", "UNKNOWN") for e in evals)
    decision_counts = Counter(e.get("decision", "UNKNOWN") for e in evals)
    correct = sum(1 for e in evals if e.get("decision") == e.get("expected_decision"))
    bad_passes = sum(1 for e in evals if e.get("decision") == "PASS" and e.get("expected_decision") != "PASS")
    unsafe_passes = sum(
        1
        for e in evals
        if e.get("decision") == "PASS" and e.get("gold_review_label") in {"INCORRECT", "UNUSABLE"}
    )

    return {
        "run_id": run_dir.name,
        "method": evals[0].get("retrieval_method", "UNKNOWN") if evals else "UNKNOWN",
        "num_samples": n,
        "full_match": retrieval_counts.get("full_match", 0),
        "wrong_section": retrieval_counts.get("wrong_section", 0),
        "missing_context": retrieval_counts.get("missing_context", 0),
        "review_rate_pct": pct(decision_counts.get("NEEDS_REVIEW", 0), n),
        "accuracy_pct": pct(correct, n),
        "bad_passes": bad_passes,
        "unsafe_auto_passes": unsafe_passes,
    }


def print_table(rows: list[dict[str, Any]]) -> None:
    print("\nRetrieval Method Comparison")
    print("---------------------------")
    print(f"{'Method':16s} {'full_match':>11s} {'wrong_section':>14s} {'review_rate':>12s} {'accuracy':>10s}")
    for row in rows:
        print(
            f"{row['method']:16s} {row['full_match']:11d} {row['wrong_section']:14d} "
            f"{row['review_rate_pct']:11.2f}% {row['accuracy_pct']:9.2f}%"
        )


def main(run_dirs: list[str], json_out: str | None = None, csv_out: str | None = None) -> None:
    rows = [summarize_run(Path(run_dir)) for run_dir in run_dirs]
    print_table(rows)

    if json_out:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"\nWrote JSON: {out_path}")

    if csv_out:
        out_path = Path(csv_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote CSV: {out_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compare retrieval methods across evaluated runs.")
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument("--json-out")
    parser.add_argument("--csv-out")
    args = parser.parse_args()
    main(args.run_dirs, json_out=args.json_out, csv_out=args.csv_out)
