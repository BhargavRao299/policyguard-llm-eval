from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any, Callable

from src.compare_runs import read_jsonl


MetricFn = Callable[[list[dict[str, Any]]], float]


def pct(value: float) -> float:
    return round(value * 100.0, 2)


def expected_accuracy(evals: list[dict[str, Any]]) -> float:
    labeled = [e for e in evals if e.get("expected_decision")]
    if not labeled:
        return 0.0
    return sum(1 for e in labeled if e.get("decision") == e.get("expected_decision")) / len(labeled)


def human_review_rate(evals: list[dict[str, Any]]) -> float:
    return sum(1 for e in evals if e.get("decision") == "NEEDS_REVIEW") / len(evals) if evals else 0.0


def bad_pass_rate(evals: list[dict[str, Any]]) -> float:
    if not evals:
        return 0.0
    return sum(1 for e in evals if e.get("decision") == "PASS" and e.get("expected_decision") != "PASS") / len(evals)


def unsafe_auto_pass_rate(evals: list[dict[str, Any]]) -> float:
    if not evals:
        return 0.0
    return sum(
        1
        for e in evals
        if e.get("decision") == "PASS" and e.get("gold_review_label") in {"INCORRECT", "UNUSABLE"}
    ) / len(evals)


METRICS: dict[str, MetricFn] = {
    "expected_accuracy": expected_accuracy,
    "human_review_rate": human_review_rate,
    "bad_pass_rate": bad_pass_rate,
    "unsafe_auto_pass_rate": unsafe_auto_pass_rate,
}


def bootstrap_ci(
    rows: list[dict[str, Any]],
    metric_fn: MetricFn,
    iterations: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    if not rows:
        return {"estimate_pct": 0.0, "ci_low_pct": 0.0, "ci_high_pct": 0.0}

    rng = random.Random(seed)
    n = len(rows)
    estimates = []
    for _ in range(iterations):
        sample = [rows[rng.randrange(n)] for _ in range(n)]
        estimates.append(metric_fn(sample))
    estimates.sort()
    low = estimates[int(0.025 * (iterations - 1))]
    high = estimates[int(0.975 * (iterations - 1))]
    return {
        "estimate_pct": pct(metric_fn(rows)),
        "ci_low_pct": pct(low),
        "ci_high_pct": pct(high),
    }


def paired_difference_ci(
    evals_a: list[dict[str, Any]],
    evals_b: list[dict[str, Any]],
    metric_name: str,
    iterations: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    by_a = {str(e.get("sample_id")): e for e in evals_a}
    by_b = {str(e.get("sample_id")): e for e in evals_b}
    paired_ids = sorted(set(by_a).intersection(by_b))
    pairs = [(by_a[sid], by_b[sid]) for sid in paired_ids]
    if not pairs:
        return {"delta_pct_points": 0.0, "ci_low_pct_points": 0.0, "ci_high_pct_points": 0.0}

    metric_fn = METRICS[metric_name]
    rng = random.Random(seed)
    n = len(pairs)
    deltas = []
    for _ in range(iterations):
        sampled = [pairs[rng.randrange(n)] for _ in range(n)]
        sample_a = [a for a, _b in sampled]
        sample_b = [b for _a, b in sampled]
        deltas.append(metric_fn(sample_b) - metric_fn(sample_a))
    deltas.sort()
    low = deltas[int(0.025 * (iterations - 1))]
    high = deltas[int(0.975 * (iterations - 1))]
    return {
        "delta_pct_points": pct(metric_fn(evals_b) - metric_fn(evals_a)),
        "ci_low_pct_points": pct(low),
        "ci_high_pct_points": pct(high),
    }


def sign_test_p_value(evals_a: list[dict[str, Any]], evals_b: list[dict[str, Any]]) -> dict[str, Any]:
    by_a = {str(e.get("sample_id")): e for e in evals_a}
    by_b = {str(e.get("sample_id")): e for e in evals_b}
    improved = 0
    worsened = 0
    tied = 0
    for sid in sorted(set(by_a).intersection(by_b)):
        a_correct = by_a[sid].get("decision") == by_a[sid].get("expected_decision")
        b_correct = by_b[sid].get("decision") == by_b[sid].get("expected_decision")
        if b_correct and not a_correct:
            improved += 1
        elif a_correct and not b_correct:
            worsened += 1
        else:
            tied += 1

    trials = improved + worsened
    if trials == 0:
        p_value = 1.0
    else:
        observed = min(improved, worsened)
        tail = sum(_comb(trials, k) for k in range(observed + 1)) / (2**trials)
        p_value = min(1.0, 2 * tail)
    return {
        "test": "paired_sign_test_expected_accuracy",
        "improved": improved,
        "worsened": worsened,
        "tied": tied,
        "p_value": round(p_value, 6),
    }


def _comb(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    k = min(k, n - k)
    numerator = 1
    denominator = 1
    for i in range(1, k + 1):
        numerator *= n - (k - i)
        denominator *= i
    return numerator // denominator


def analyze(run_a: Path, run_b: Path | None, iterations: int, seed: int) -> dict[str, Any]:
    evals_a = read_jsonl(run_a / "evals.jsonl")
    if not evals_a:
        raise FileNotFoundError(f"Missing or empty evals.jsonl: {run_a / 'evals.jsonl'}")

    summary: dict[str, Any] = {
        "run_a": run_a.name,
        "bootstrap_iterations": iterations,
        "seed": seed,
        "metrics": {
            name: bootstrap_ci(evals_a, fn, iterations=iterations, seed=seed)
            for name, fn in METRICS.items()
        },
    }

    if run_b is not None:
        evals_b = read_jsonl(run_b / "evals.jsonl")
        if not evals_b:
            raise FileNotFoundError(f"Missing or empty evals.jsonl: {run_b / 'evals.jsonl'}")
        summary["run_b"] = run_b.name
        summary["metrics_b"] = {
            name: bootstrap_ci(evals_b, fn, iterations=iterations, seed=seed)
            for name, fn in METRICS.items()
        }
        summary["paired_differences"] = {
            name: paired_difference_ci(evals_a, evals_b, name, iterations=iterations, seed=seed)
            for name in METRICS
        }
        summary["paired_test"] = sign_test_p_value(evals_a, evals_b)

    return summary


def write_outputs(summary: dict[str, Any], json_out: str | None, csv_out: str | None) -> None:
    if json_out:
        path = Path(json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Wrote JSON: {path}")
    if csv_out:
        path = Path(csv_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["scope", "metric", "estimate_pct", "ci_low_pct", "ci_high_pct", "delta_pct_points"],
            )
            writer.writeheader()
            for metric, values in summary.get("metrics", {}).items():
                writer.writerow({"scope": "run_a", "metric": metric, **values, "delta_pct_points": ""})
            for metric, values in summary.get("metrics_b", {}).items():
                writer.writerow({"scope": "run_b", "metric": metric, **values, "delta_pct_points": ""})
            for metric, values in summary.get("paired_differences", {}).items():
                writer.writerow(
                    {
                        "scope": "paired_difference_b_minus_a",
                        "metric": metric,
                        "estimate_pct": "",
                        "ci_low_pct": values["ci_low_pct_points"],
                        "ci_high_pct": values["ci_high_pct_points"],
                        "delta_pct_points": values["delta_pct_points"],
                    }
                )
        print(f"Wrote CSV: {path}")


def print_summary(summary: dict[str, Any]) -> None:
    print("\nStatistical Summary")
    print("-------------------")
    print(f"Run A: {summary['run_a']}")
    if "run_b" in summary:
        print(f"Run B: {summary['run_b']}")
    for metric, values in summary["metrics"].items():
        print(f"A {metric}: {values['estimate_pct']:.2f}% [{values['ci_low_pct']:.2f}%, {values['ci_high_pct']:.2f}%]")
    for metric, values in summary.get("metrics_b", {}).items():
        print(f"B {metric}: {values['estimate_pct']:.2f}% [{values['ci_low_pct']:.2f}%, {values['ci_high_pct']:.2f}%]")
    for metric, values in summary.get("paired_differences", {}).items():
        print(
            f"Delta {metric}: {values['delta_pct_points']:+.2f} pp "
            f"[{values['ci_low_pct_points']:+.2f}, {values['ci_high_pct_points']:+.2f}]"
        )
    if "paired_test" in summary:
        test = summary["paired_test"]
        print(f"Paired sign test p-value: {test['p_value']} ({test['improved']} improved, {test['worsened']} worsened)")


def main(
    run_a: str,
    run_b: str | None = None,
    iterations: int = 2000,
    seed: int = 42,
    json_out: str | None = None,
    csv_out: str | None = None,
) -> None:
    summary = analyze(Path(run_a), Path(run_b) if run_b else None, iterations=iterations, seed=seed)
    print_summary(summary)
    write_outputs(summary, json_out=json_out, csv_out=csv_out)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Bootstrap confidence intervals and paired run comparisons.")
    parser.add_argument("run_a")
    parser.add_argument("run_b", nargs="?")
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json-out")
    parser.add_argument("--csv-out")
    args = parser.parse_args()
    main(
        run_a=args.run_a,
        run_b=args.run_b,
        iterations=args.iterations,
        seed=args.seed,
        json_out=args.json_out,
        csv_out=args.csv_out,
    )
