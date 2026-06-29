from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.compare_runs import deployment_metrics
from src.compare_runs import read_jsonl


def pct(n: int, d: int) -> float:
    return round((n / d) * 100.0, 2) if d else 0.0


def section_failure_rates(evals: list[dict[str, Any]]) -> dict[str, float]:
    totals = Counter()
    failures = Counter()
    for e in evals:
        sections = ((e.get("metrics") or {}).get("policy_qa") or {}).get("sections", []) or []
        if not sections and e.get("expected_policy_section"):
            sections = [e.get("expected_policy_section")]
        for section in sections:
            section = str(section)
            totals[section] += 1
            if e.get("decision") != e.get("expected_decision"):
                failures[section] += 1
    return {section: pct(failures[section], total) for section, total in totals.items()}


def flag_counts(evals: list[dict[str, Any]]) -> Counter:
    counts = Counter()
    for e in evals:
        counts.update(e.get("flags", []) or [])
    return counts


def retrieval_wrong_section_rate(evals: list[dict[str, Any]]) -> float:
    labeled = [e for e in evals if e.get("retrieval_quality")]
    return pct(sum(1 for e in labeled if e.get("retrieval_quality") == "wrong_section"), len(labeled))


def analyze_drift(baseline_run: Path, candidate_run: Path) -> dict[str, Any]:
    baseline = read_jsonl(baseline_run / "evals.jsonl")
    candidate = read_jsonl(candidate_run / "evals.jsonl")
    if not baseline:
        raise FileNotFoundError(f"Missing or empty evals.jsonl: {baseline_run / 'evals.jsonl'}")
    if not candidate:
        raise FileNotFoundError(f"Missing or empty evals.jsonl: {candidate_run / 'evals.jsonl'}")

    base_metrics = deployment_metrics(baseline)
    cand_metrics = deployment_metrics(candidate)
    alerts = []

    review_delta = cand_metrics["human_review_rate_pct"] - base_metrics["human_review_rate_pct"]
    if review_delta > 10.0:
        alerts.append(f"Human review rate increased by {review_delta:.2f} percentage points.")

    if base_metrics["unsafe_auto_passes"] == 0 and cand_metrics["unsafe_auto_passes"] > 0:
        alerts.append(f"Unsafe auto-passes increased from 0 to {cand_metrics['unsafe_auto_passes']}.")

    wrong_delta = retrieval_wrong_section_rate(candidate) - retrieval_wrong_section_rate(baseline)
    if wrong_delta > 5.0:
        alerts.append(f"Retrieval wrong-section rate increased by {wrong_delta:.2f} percentage points.")

    accuracy_delta = cand_metrics["expected_decision_accuracy_pct"] - base_metrics["expected_decision_accuracy_pct"]
    if accuracy_delta < -5.0:
        alerts.append(f"Expected-decision accuracy dropped by {abs(accuracy_delta):.2f} percentage points.")

    base_sections = section_failure_rates(baseline)
    cand_sections = section_failure_rates(candidate)
    section_deltas = {
        section: round(cand_sections.get(section, 0.0) - base_sections.get(section, 0.0), 2)
        for section in sorted(set(base_sections).union(cand_sections))
    }
    spiking_sections = {
        section: delta for section, delta in section_deltas.items() if delta > 10.0
    }
    for section, delta in sorted(spiking_sections.items(), key=lambda item: item[1], reverse=True):
        alerts.append(f"{section} failure rate increased by {delta:.2f} percentage points.")

    base_flags = flag_counts(baseline)
    cand_flags = flag_counts(candidate)
    flag_deltas = {
        flag: cand_flags.get(flag, 0) - base_flags.get(flag, 0)
        for flag in sorted(set(base_flags).union(cand_flags))
    }
    largest_flag_increases = sorted(flag_deltas.items(), key=lambda item: item[1], reverse=True)[:10]

    return {
        "baseline_run": baseline_run.name,
        "candidate_run": candidate_run.name,
        "baseline_deployment": base_metrics,
        "candidate_deployment": cand_metrics,
        "deltas": {
            "human_review_rate_pct_points": round(review_delta, 2),
            "expected_decision_accuracy_pct_points": round(accuracy_delta, 2),
            "retrieval_wrong_section_rate_pct_points": round(wrong_delta, 2),
        },
        "section_failure_rate_deltas_pct_points": section_deltas,
        "largest_flag_increases": largest_flag_increases,
        "alerts": alerts,
    }


def print_report(summary: dict[str, Any]) -> None:
    print("\nDrift Report")
    print("------------")
    print(f"Baseline: {summary['baseline_run']}")
    print(f"Candidate: {summary['candidate_run']}")
    for key, value in summary["deltas"].items():
        print(f"{key}: {value:+.2f}")
    if summary["alerts"]:
        print("\nDrift Alerts:")
        for alert in summary["alerts"]:
            print(f"- {alert}")
    else:
        print("\nDrift Alerts: none")
    print("\nLargest flag increases:")
    for flag, delta in summary["largest_flag_increases"]:
        if delta > 0:
            print(f"- {flag}: +{delta}")


def main(baseline_run: str, candidate_run: str, json_out: str | None = None) -> None:
    summary = analyze_drift(Path(baseline_run), Path(candidate_run))
    print_report(summary)
    if json_out:
        path = Path(json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nWrote JSON: {path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Detect evaluation metric drift across two runs.")
    parser.add_argument("baseline_run")
    parser.add_argument("candidate_run")
    parser.add_argument("--json-out")
    args = parser.parse_args()
    main(args.baseline_run, args.candidate_run, json_out=args.json_out)
