from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.validation import EXPECTED_DECISIONS
from src.validation import GOLD_REVIEW_LABELS
from src.validation import RETRIEVAL_QUALITIES
from src.validation import RISK_LEVELS
from src.validation import validate_samples


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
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


def build_data_quality_summary(run_dir: Path) -> dict[str, Any]:
    samples = read_jsonl(run_dir / "samples.jsonl")
    evals = read_jsonl(run_dir / "evals.jsonl")
    reviews = read_jsonl(run_dir / "reviews.jsonl")
    issues = validate_samples(samples)

    sample_ids = [str(sample.get("sample_id")) for sample in samples if sample.get("sample_id")]
    duplicate_sample_ids = len(sample_ids) - len(set(sample_ids))

    missing_gold_labels = sum(1 for sample in samples if sample.get("gold_review_label") not in GOLD_REVIEW_LABELS)
    missing_expected_decisions = sum(1 for sample in samples if sample.get("expected_decision") not in EXPECTED_DECISIONS)
    missing_risk_levels = sum(
        1
        for sample in samples
        if sample.get("task_type") == "policy_qa"
        and str((sample.get("expected") or {}).get("risk_level", "")).lower() not in RISK_LEVELS
    )
    missing_policy_sections = sum(
        1
        for sample in samples
        if sample.get("task_type") == "policy_qa"
        and not ((sample.get("synthetic_metadata") or {}).get("policy_section"))
    )
    retrieval_context_missing = sum(
        1
        for sample in samples
        if sample.get("task_type") == "policy_qa"
        and not ((sample.get("input") or {}).get("retrieved_context"))
    )
    invalid_retrieval_quality = sum(
        1
        for sample in samples
        if "retrieval_quality" in sample and sample.get("retrieval_quality") not in RETRIEVAL_QUALITIES
    )

    return {
        "run_id": run_dir.name,
        "total_samples": len(samples),
        "total_evals": len(evals),
        "total_reviews": len(reviews),
        "invalid_samples": len({issue.sample_id for issue in issues}),
        "validation_issues": len(issues),
        "duplicate_sample_ids": duplicate_sample_ids,
        "missing_gold_labels": missing_gold_labels,
        "missing_expected_decisions": missing_expected_decisions,
        "missing_risk_levels": missing_risk_levels,
        "missing_policy_sections": missing_policy_sections,
        "retrieval_context_missing": retrieval_context_missing,
        "invalid_retrieval_quality": invalid_retrieval_quality,
        "task_type_counts": dict(Counter(str(sample.get("task_type", "UNKNOWN")) for sample in samples)),
        "retrieval_quality_counts": dict(Counter(str(sample.get("retrieval_quality", "UNKNOWN")) for sample in samples)),
        "issue_examples": [issue.format() for issue in issues[:10]],
    }


def print_report(summary: dict[str, Any]) -> None:
    print("\nData Quality Report")
    print("-------------------")
    print(f"Run ID: {summary['run_id']}")
    print(f"Total samples: {summary['total_samples']}")
    print(f"Invalid samples: {summary['invalid_samples']}")
    print(f"Validation issues: {summary['validation_issues']}")
    print(f"Missing gold labels: {summary['missing_gold_labels']}")
    print(f"Missing expected decisions: {summary['missing_expected_decisions']}")
    print(f"Missing risk levels: {summary['missing_risk_levels']}")
    print(f"Missing policy sections: {summary['missing_policy_sections']}")
    print(f"Duplicate sample IDs: {summary['duplicate_sample_ids']}")
    print(f"Invalid retrieval quality: {summary['invalid_retrieval_quality']}")
    print(f"Retrieval context missing: {summary['retrieval_context_missing']}")
    print(f"Eval records: {summary['total_evals']}")
    print(f"Review records: {summary['total_reviews']}")
    print(f"Task type counts: {summary['task_type_counts']}")
    print(f"Retrieval quality counts: {summary['retrieval_quality_counts']}")

    if summary["issue_examples"]:
        print("\nIssue examples:")
        for issue in summary["issue_examples"]:
            print(f"- {issue}")


def main(run_dir: str, json_out: str | None = None) -> None:
    summary = build_data_quality_summary(Path(run_dir))
    print_report(summary)
    if json_out:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nWrote JSON: {out_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate a data quality report for a run directory.")
    parser.add_argument("run_dir")
    parser.add_argument("--json-out")
    args = parser.parse_args()

    main(args.run_dir, json_out=args.json_out)
