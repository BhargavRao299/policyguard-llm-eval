from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any

from src.compare_runs import summarize_run


METRICS = [
    "expected_decision_accuracy_pct",
    "bad_passes",
    "unsafe_auto_passes",
    "human_review_rate_pct",
    "review_waste",
    "review_waste_rate_pct",
    "safety_score",
]


def _run_seed(run_dir: Path) -> int | None:
    run_json = run_dir / "run.json"
    if not run_json.exists():
        return None
    record = json.loads(run_json.read_text(encoding="utf-8"))
    seed = record.get("seed")
    return int(seed) if seed is not None else None


def summarize_seed_runs(run_dirs: list[Path]) -> dict[str, Any]:
    run_summaries: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        summary = summarize_run(run_dir)
        summary["seed"] = _run_seed(run_dir)
        run_summaries.append(summary)

    metric_rows = []
    for metric in METRICS:
        values = [float(run["deployment"].get(metric, 0)) for run in run_summaries]
        metric_rows.append(
            {
                "metric": metric,
                "mean": round(mean(values), 2) if values else 0.0,
                "min": round(min(values), 2) if values else 0.0,
                "max": round(max(values), 2) if values else 0.0,
            }
        )

    return {
        "num_runs": len(run_summaries),
        "runs": [
            {
                "run_id": run["run_id"],
                "seed": run.get("seed"),
                "num_samples": run["num_samples"],
                "evaluator_mode": run["evaluator_mode"],
                "deployment": run["deployment"],
            }
            for run in run_summaries
        ],
        "metrics": metric_rows,
    }


def print_summary(summary: dict[str, Any]) -> None:
    print("\nRepeated Seed Summary")
    print("---------------------")
    print(f"Runs: {summary['num_runs']}")
    print(f"{'Metric':38s} {'Mean':>10s} {'Min':>10s} {'Max':>10s}")
    for row in summary["metrics"]:
        label = row["metric"].replace("_pct", "").replace("_", " ")
        print(f"{label:38s} {row['mean']:10.2f} {row['min']:10.2f} {row['max']:10.2f}")


def write_outputs(summary: dict[str, Any], json_out: str | None, csv_out: str | None) -> None:
    if json_out:
        path = Path(json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nWrote JSON: {path}")

    if csv_out:
        path = Path(csv_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["metric", "mean", "min", "max"])
            writer.writeheader()
            writer.writerows(summary["metrics"])
        print(f"Wrote CSV: {path}")


def main(run_dirs: list[str], json_out: str | None = None, csv_out: str | None = None) -> None:
    summary = summarize_seed_runs([Path(run_dir) for run_dir in run_dirs])
    print_summary(summary)
    write_outputs(summary, json_out=json_out, csv_out=csv_out)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Aggregate deployment metrics across repeated seed runs.")
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument("--json-out")
    parser.add_argument("--csv-out")
    args = parser.parse_args()
    main(args.run_dirs, json_out=args.json_out, csv_out=args.csv_out)
