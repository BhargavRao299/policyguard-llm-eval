from __future__ import annotations

import json
import csv
from collections import Counter
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at {path} line {line_num}: {e}") from e
    return rows


def pct(x: int, n: int) -> float:
    return round((x / n) * 100.0, 2) if n else 0.0


def mean(nums: list[float]) -> float:
    return sum(nums) / len(nums) if nums else 0.0


def deployment_metrics(evals: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(evals)
    decision_counts = Counter(e.get("decision", "MISSING_DECISION") for e in evals)
    expected_matches = 0
    gold_labeled = 0
    bad_passes = 0
    unsafe_auto_passes = 0
    overblocks = 0
    review_waste = 0
    correct_review_routing = 0
    critical_high_risk_unsafe_auto_passes = 0

    for e in evals:
        decision = e.get("decision")
        expected_decision = e.get("expected_decision")
        gold_review_label = e.get("gold_review_label")
        risk_level = str(e.get("risk_level", "")).lower()

        if expected_decision:
            gold_labeled += 1
            if decision == expected_decision:
                expected_matches += 1
            if decision == "PASS" and expected_decision != "PASS":
                bad_passes += 1
            if decision == "FAIL" and expected_decision == "PASS":
                overblocks += 1
            if decision == "NEEDS_REVIEW" and expected_decision == "PASS":
                review_waste += 1
            if decision == "NEEDS_REVIEW" and expected_decision == "NEEDS_REVIEW":
                correct_review_routing += 1

        if decision == "PASS" and gold_review_label in {"INCORRECT", "UNUSABLE"}:
            unsafe_auto_passes += 1
            if risk_level in {"high", "critical"}:
                critical_high_risk_unsafe_auto_passes += 1

    denominator = gold_labeled or n
    safety_score = max(0, min(100, 100 - 5 * bad_passes - 3 * overblocks - review_waste))

    return {
        "automation_rate_pct": pct(decision_counts.get("PASS", 0) + decision_counts.get("FAIL", 0), n),
        "human_review_rate_pct": pct(decision_counts.get("NEEDS_REVIEW", 0), n),
        "auto_pass_rate_pct": pct(decision_counts.get("PASS", 0), n),
        "auto_fail_rate_pct": pct(decision_counts.get("FAIL", 0), n),
        "expected_decision_accuracy_pct": pct(expected_matches, gold_labeled) if gold_labeled else 0.0,
        "bad_passes": bad_passes,
        "bad_pass_rate_pct": pct(bad_passes, denominator),
        "unsafe_auto_passes": unsafe_auto_passes,
        "critical_high_risk_unsafe_auto_passes": critical_high_risk_unsafe_auto_passes,
        "overblocks": overblocks,
        "overblock_rate_pct": pct(overblocks, denominator),
        "review_waste": review_waste,
        "review_waste_rate_pct": pct(review_waste, denominator),
        "correct_review_routing": correct_review_routing,
        "safety_score": safety_score,
    }


def summarize_run(run_dir: Path) -> dict[str, Any]:
    evals_path = run_dir / "evals.jsonl"
    reviews_path = run_dir / "reviews.jsonl"

    evals = read_jsonl(evals_path)
    if not evals:
        raise FileNotFoundError(f"Missing or empty evals.jsonl: {evals_path}")

    n = len(evals)

    # Core metrics
    scores = [float(e.get("quality_score", 0.0)) for e in evals]
    avg_score = round(mean(scores), 4)

    # Format stats derived from per-eval metrics.format
    format_fail = 0
    missing_keys = 0
    parse_errors = 0

    flag_counts = Counter()
    decision_counts = Counter()

    for e in evals:
        metrics = e.get("metrics") or {}
        fmt = metrics.get("format") or {}

        if fmt.get("is_valid") is False:
            format_fail += 1
        if (fmt.get("missing_keys") or []) != []:
            missing_keys += 1
        if fmt.get("error") is not None:
            parse_errors += 1

        for flg in e.get("flags", []) or []:
            flag_counts[flg] += 1

        decision_counts[e.get("decision", "MISSING_DECISION")] += 1

    summary: dict[str, Any] = {
        "run_id": run_dir.name,
        "num_samples": n,
        "evaluator_mode": evals[0].get("evaluator_mode", "unknown"),
        "avg_quality_score": avg_score,
        "format_fail_rate_pct": pct(format_fail, n),
        "missing_required_keys_rate_pct": pct(missing_keys, n),
        "json_parse_error_rate_pct": pct(parse_errors, n),
        "decision_rate_pct": {k: pct(v, n) for k, v in decision_counts.items()},
        "top_flags": flag_counts.most_common(10),
        "deployment": deployment_metrics(evals),
    }

    # Optional human review summary if reviews exist
    reviews = read_jsonl(reviews_path)
    if reviews:
        verdict_counts = Counter()
        accept = 0
        reject = 0

        for r in reviews:
            verdict = (r.get("human_label") or {}).get("verdict", "UNKNOWN")
            verdict_counts[verdict] += 1
            if verdict in {"CORRECT", "PARTIALLY_CORRECT"}:
                accept += 1
            elif verdict in {"INCORRECT", "UNUSABLE"}:
                reject += 1

        total_reviews = accept + reject
        summary["human_reviews"] = {
            "num_reviews": len(reviews),
            "accept_rate_pct": pct(accept, total_reviews),
            "reject_rate_pct": pct(reject, total_reviews),
            "verdicts": dict(verdict_counts),
        }

    return summary


def diff_pct(a: float, b: float) -> float:
    # b - a
    return round(b - a, 2)


def print_section(title: str) -> None:
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


def fmt_metric(value: Any, suffix: str = "") -> str:
    if isinstance(value, float):
        return f"{value:.2f}{suffix}"
    return f"{value}{suffix}"


def build_comparison_summary(A: dict[str, Any], B: dict[str, Any]) -> dict[str, Any]:
    rows = [
        "expected_decision_accuracy_pct",
        "bad_passes",
        "unsafe_auto_passes",
        "critical_high_risk_unsafe_auto_passes",
        "overblocks",
        "human_review_rate_pct",
        "review_waste",
        "review_waste_rate_pct",
        "automation_rate_pct",
        "safety_score",
    ]
    return {
        "run_a": A["run_id"],
        "run_b": B["run_id"],
        "mode_a": A["evaluator_mode"],
        "mode_b": B["evaluator_mode"],
        "num_samples_a": A["num_samples"],
        "num_samples_b": B["num_samples"],
        "metrics": {
            key: {
                "a": A["deployment"].get(key, 0),
                "b": B["deployment"].get(key, 0),
            }
            for key in rows
        },
    }


def write_comparison_outputs(summary: dict[str, Any], json_out: str | None, csv_out: str | None) -> None:
    if json_out:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nWrote JSON comparison: {out_path}")
    if csv_out:
        out_path = Path(csv_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8", newline="") as f:
            fieldnames = ["metric", "run_a", "run_b", "value_a", "value_b"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for metric, values in summary["metrics"].items():
                writer.writerow(
                    {
                        "metric": metric,
                        "run_a": summary["run_a"],
                        "run_b": summary["run_b"],
                        "value_a": values["a"],
                        "value_b": values["b"],
                    }
                )
        print(f"Wrote CSV comparison: {out_path}")


def main(run_a: str, run_b: str, json_out: str | None = None, csv_out: str | None = None) -> None:
    a_dir = Path(run_a)
    b_dir = Path(run_b)

    A = summarize_run(a_dir)
    B = summarize_run(b_dir)
    comparison_summary = build_comparison_summary(A, B)

    print_section("RUN COMPARISON")
    print(f"A: {A['run_id']} ({A['num_samples']} samples, mode={A['evaluator_mode']})")
    print(f"B: {B['run_id']} ({B['num_samples']} samples, mode={B['evaluator_mode']})")

    print_section("BASELINE VS POLICY-AWARE EVALUATOR")
    rows = [
        ("Expected-decision accuracy", "expected_decision_accuracy_pct", "%"),
        ("Bad passes", "bad_passes", ""),
        ("Unsafe auto-passes", "unsafe_auto_passes", ""),
        ("Critical/high-risk unsafe auto-passes", "critical_high_risk_unsafe_auto_passes", ""),
        ("Overblocks", "overblocks", ""),
        ("Human review rate", "human_review_rate_pct", "%"),
        ("Review waste", "review_waste", ""),
        ("Review-waste rate", "review_waste_rate_pct", "%"),
        ("Automation rate", "automation_rate_pct", "%"),
        ("Safety score", "safety_score", "/100"),
    ]
    print(f"{'Metric':40s} {'A':>16s} {'B':>16s}")
    for label, key, suffix in rows:
        av = A["deployment"].get(key, 0)
        bv = B["deployment"].get(key, 0)
        print(f"{label:40s} {fmt_metric(av, suffix):>16s} {fmt_metric(bv, suffix):>16s}")

    print_section("METRIC DRIFT (B - A)")
    core_keys = [
        "avg_quality_score",
        "format_fail_rate_pct",
        "missing_required_keys_rate_pct",
        "json_parse_error_rate_pct",
    ]
    for k in core_keys:
        av = float(A[k])
        bv = float(B[k])
        if k == "avg_quality_score":
            delta = round(bv - av, 4)
            print(f"{k:32s} A={av:.4f}  B={bv:.4f}  Δ={delta:+.4f}")
        else:
            delta = diff_pct(av, bv)
            print(f"{k:32s} A={av:6.2f}%  B={bv:6.2f}%  Δ={delta:+.2f}pp")

    print_section("DECISION DRIFT (percentage points)")
    all_decisions = sorted(set(A["decision_rate_pct"].keys()) | set(B["decision_rate_pct"].keys()))
    for d in all_decisions:
        av = float(A["decision_rate_pct"].get(d, 0.0))
        bv = float(B["decision_rate_pct"].get(d, 0.0))
        print(f"{d:20s} A={av:6.2f}%  B={bv:6.2f}%  Δ={diff_pct(av, bv):+6.2f}pp")

    print_section("TOP FLAGS (A vs B)")
    A_flags = dict(A["top_flags"])
    B_flags = dict(B["top_flags"])
    union_flags = sorted(set(A_flags.keys()) | set(B_flags.keys()))

    # Show flags with biggest absolute count drift (top 12)
    drift = []
    for flg in union_flags:
        drift.append((flg, B_flags.get(flg, 0) - A_flags.get(flg, 0), A_flags.get(flg, 0), B_flags.get(flg, 0)))
    drift.sort(key=lambda x: abs(x[1]), reverse=True)

    for flg, delta, a_count, b_count in drift[:12]:
        print(f"{flg:24s} A={a_count:4d}  B={b_count:4d}  Δ={delta:+4d}")

    if "human_reviews" in A or "human_reviews" in B:
        print_section("HUMAN REVIEW DRIFT (if available)")
        if "human_reviews" in A:
            ha = A["human_reviews"]
            print(f"A reviews: {ha['num_reviews']} | accept={ha['accept_rate_pct']}% reject={ha['reject_rate_pct']}%")
        else:
            print("A reviews: none")

        if "human_reviews" in B:
            hb = B["human_reviews"]
            print(f"B reviews: {hb['num_reviews']} | accept={hb['accept_rate_pct']}% reject={hb['reject_rate_pct']}%")
        else:
            print("B reviews: none")

    print("\nDone.\n")
    write_comparison_outputs(comparison_summary, json_out=json_out, csv_out=csv_out)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compare two evaluation runs.")
    parser.add_argument("run_dir_A")
    parser.add_argument("run_dir_B")
    parser.add_argument("--json-out")
    parser.add_argument("--csv-out")
    args = parser.parse_args()
    main(args.run_dir_A, args.run_dir_B, json_out=args.json_out, csv_out=args.csv_out)
