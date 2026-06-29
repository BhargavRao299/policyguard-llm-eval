from __future__ import annotations

import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

from src.compare_runs import deployment_metrics
from src.compare_runs import read_jsonl


DEFAULT_RUN_DIRS = [
    Path("data/runs/2026-06-14_policy_qa_200_baseline_v1"),
    Path("data/runs/2026-06-14_policy_qa_200_policyaware_v1"),
    Path("data/runs/2026-06-14_policy_qa_200_retrieval_token_overlap_v1"),
    Path("data/runs/2026-06-14_policy_qa_200_retrieval_tfidf_v1"),
    Path("data/runs/2026-06-14_policy_qa_200_prompt_repro_v1"),
    Path("data/runs/2026-06-14_policy_qa_200_prompt_repro_v2"),
]


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: list[str] = []
        seen = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    keys.append(key)
                    seen.add(key)
        fieldnames = keys
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def pct(numerator: int, denominator: int) -> float:
    return round((numerator / denominator) * 100.0, 2) if denominator else 0.0


def run_label(run_id: str) -> str:
    if "baseline" in run_id:
        return "Baseline"
    if "policyaware" in run_id:
        return "Policy-Aware"
    if "retrieval_tfidf" in run_id:
        return "Retrieval-Aware TF-IDF"
    if "retrieval_token_overlap" in run_id:
        return "Retrieval-Aware Token Overlap"
    if "prompt_repro_v1" in run_id or "prompt_v1" in run_id:
        return "Prompt v1"
    if "prompt_repro_v2" in run_id or "prompt_v2" in run_id:
        return "Prompt v2"
    return run_id


def experiment_family(run_id: str) -> str:
    if "prompt" in run_id:
        return "Prompt Comparison"
    if "retrieval" in run_id:
        return "Retrieval Comparison"
    if "baseline" in run_id or "policyaware" in run_id:
        return "Evaluator Comparison"
    return "Other"


def retrieval_metrics(evals: list[dict[str, Any]]) -> dict[str, Any]:
    labeled = [
        e
        for e in evals
        if e.get("expected_policy_section") and e.get("retrieved_sections") is not None
    ]
    recall_at_1 = 0
    recall_at_2 = 0
    missing_context = 0
    wrong_section = 0
    for e in labeled:
        expected = e.get("expected_policy_section")
        retrieved = e.get("retrieved_sections") or []
        if not retrieved:
            missing_context += 1
        if expected in retrieved[:1]:
            recall_at_1 += 1
        if expected in retrieved[:2]:
            recall_at_2 += 1
        if expected not in retrieved:
            wrong_section += 1
    n = len(labeled)
    return {
        "retrieval_labeled": n,
        "recall_at_1_pct": pct(recall_at_1, n),
        "recall_at_2_pct": pct(recall_at_2, n),
        "wrong_section_rate_pct": pct(wrong_section, n),
        "missing_context_rate_pct": pct(missing_context, n),
    }


def load_fact_rows_from_sqlite(db_path: Path) -> list[dict[str, Any]]:
    if not db_path.exists():
        return []
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = [dict(row) for row in conn.execute("select * from fact_evaluations")]
    finally:
        conn.close()
    for row in rows:
        row["run_label"] = run_label(str(row.get("run_id", "")))
        row["experiment_family"] = experiment_family(str(row.get("run_id", "")))
    return rows


def fact_rows_from_run_dirs(run_dirs: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for run_dir in run_dirs:
        for e in read_jsonl(run_dir / "evals.jsonl"):
            metrics = e.get("metrics") or {}
            policy = metrics.get("policy_qa") or {}
            run_id = run_dir.name
            rows.append(
                {
                    "run_id": run_id,
                    "run_label": run_label(run_id),
                    "experiment_family": experiment_family(run_id),
                    "sample_id": e.get("sample_id"),
                    "task_type": e.get("task_type"),
                    "policy_section": e.get("expected_policy_section") or ",".join(policy.get("sections", []) or []),
                    "risk_level": e.get("risk_level"),
                    "answer_type": policy.get("answer_type") or e.get("injected_outcome"),
                    "retrieval_quality": e.get("retrieval_quality"),
                    "retrieval_method": e.get("retrieval_method"),
                    "decision": e.get("decision"),
                    "quality_score": e.get("quality_score"),
                    "expected_decision": e.get("expected_decision"),
                    "gold_review_label": e.get("gold_review_label"),
                    "is_expected_match": int(e.get("decision") == e.get("expected_decision")),
                    "is_bad_pass": int(e.get("decision") == "PASS" and e.get("expected_decision") != "PASS"),
                    "is_overblock": int(e.get("decision") == "FAIL" and e.get("expected_decision") == "PASS"),
                    "is_review_waste": int(e.get("decision") == "NEEDS_REVIEW" and e.get("expected_decision") == "PASS"),
                    "flags_json": json.dumps(e.get("flags", [])),
                }
            )
    return rows


def run_metric_rows(run_dirs: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for run_dir in run_dirs:
        evals = read_jsonl(run_dir / "evals.jsonl")
        if not evals:
            continue
        run_id = run_dir.name
        decision_counts = Counter(e.get("decision") for e in evals)
        deployment = deployment_metrics(evals)
        retrieval = retrieval_metrics(evals)
        rows.append(
            {
                "run_id": run_id,
                "run_label": run_label(run_id),
                "experiment_family": experiment_family(run_id),
                "num_samples": len(evals),
                "pass_count": decision_counts.get("PASS", 0),
                "needs_review_count": decision_counts.get("NEEDS_REVIEW", 0),
                "fail_count": decision_counts.get("FAIL", 0),
                **deployment,
                **retrieval,
            }
        )
    return rows


def flag_metric_rows(run_dirs: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for run_dir in run_dirs:
        evals = read_jsonl(run_dir / "evals.jsonl")
        bad_total = sum(1 for e in evals if e.get("gold_review_label") in {"INCORRECT", "UNUSABLE"})
        counts = Counter()
        bad = Counter()
        waste = Counter()
        prevented = Counter()
        by_section = Counter()
        for e in evals:
            flags = set(e.get("flags", []) or [])
            is_bad = e.get("gold_review_label") in {"INCORRECT", "UNUSABLE"}
            is_waste = e.get("decision") == "NEEDS_REVIEW" and e.get("expected_decision") == "PASS"
            section = e.get("expected_policy_section") or "UNKNOWN"
            for flag in flags:
                counts[flag] += 1
                if is_bad:
                    bad[flag] += 1
                if is_waste:
                    waste[flag] += 1
                if is_bad and e.get("decision") != "PASS":
                    prevented[flag] += 1
                by_section[(flag, section)] += 1
        for flag, count in counts.items():
            rows.append(
                {
                    "run_id": run_dir.name,
                    "run_label": run_label(run_dir.name),
                    "flag": flag,
                    "flag_count": count,
                    "incorrect_unusable_precision_pct": pct(bad[flag], count),
                    "incorrect_unusable_recall_pct": pct(bad[flag], bad_total),
                    "review_waste": waste[flag],
                    "bad_pass_prevention_count": prevented[flag],
                }
            )
        for (flag, section), count in by_section.items():
            rows.append(
                {
                    "run_id": run_dir.name,
                    "run_label": run_label(run_dir.name),
                    "flag": flag,
                    "policy_section": section,
                    "flag_count": count,
                    "row_type": "flag_by_section",
                }
            )
    return rows


def retrieval_metric_rows(run_dirs: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for run_dir in run_dirs:
        evals = read_jsonl(run_dir / "evals.jsonl")
        if not evals:
            continue
        method = next((e.get("retrieval_method") for e in evals if e.get("retrieval_method")), "UNKNOWN")
        quality_counts = Counter(e.get("retrieval_quality", "UNKNOWN") for e in evals)
        decision_by_quality = Counter((e.get("retrieval_quality", "UNKNOWN"), e.get("decision")) for e in evals)
        for quality, count in quality_counts.items():
            correct = sum(1 for e in evals if e.get("retrieval_quality", "UNKNOWN") == quality and e.get("decision") == e.get("expected_decision"))
            rows.append(
                {
                    "run_id": run_dir.name,
                    "run_label": run_label(run_dir.name),
                    "retrieval_method": method,
                    "retrieval_quality": quality,
                    "sample_count": count,
                    "accuracy_pct": pct(correct, count),
                    "pass_count": decision_by_quality[(quality, "PASS")],
                    "needs_review_count": decision_by_quality[(quality, "NEEDS_REVIEW")],
                    "fail_count": decision_by_quality[(quality, "FAIL")],
                    **retrieval_metrics([e for e in evals if e.get("retrieval_quality", "UNKNOWN") == quality]),
                }
            )
    return rows


def comparison_rows_from_csv(path: Path, comparison_type: str) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for row in rows:
        out.append(
            {
                "comparison_type": comparison_type,
                "metric": row.get("metric"),
                "run_a": row.get("run_a"),
                "run_b": row.get("run_b"),
                "run_a_label": run_label(str(row.get("run_a", ""))),
                "run_b_label": run_label(str(row.get("run_b", ""))),
                "value_a": row.get("value_a"),
                "value_b": row.get("value_b"),
            }
        )
    return out


def drift_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for metric, value in (data.get("deltas") or {}).items():
        rows.append(
            {
                "baseline_run": data.get("baseline_run"),
                "candidate_run": data.get("candidate_run"),
                "metric": metric,
                "delta": value,
                "alert_count": len(data.get("alerts") or []),
            }
        )
    for alert in data.get("alerts") or []:
        rows.append(
            {
                "baseline_run": data.get("baseline_run"),
                "candidate_run": data.get("candidate_run"),
                "metric": "alert",
                "alert": alert,
                "alert_count": len(data.get("alerts") or []),
            }
        )
    return rows


def export_tableau_data(
    db_path: Path = Path("data/eval_store.db"),
    out_dir: Path = Path("tableau/exports"),
    run_dirs: list[Path] | None = None,
) -> None:
    run_dirs = run_dirs or [path for path in DEFAULT_RUN_DIRS if (path / "evals.jsonl").exists()]
    fact_rows = load_fact_rows_from_sqlite(db_path) or fact_rows_from_run_dirs(run_dirs)
    write_csv(out_dir / "fact_evaluations.csv", fact_rows)
    write_csv(out_dir / "run_metrics.csv", run_metric_rows(run_dirs))
    write_csv(out_dir / "flag_metrics.csv", flag_metric_rows(run_dirs))
    write_csv(out_dir / "retrieval_metrics.csv", retrieval_metric_rows(run_dirs))

    prompt_rows = comparison_rows_from_csv(
        Path("data/runs/2026-06-14_policy_qa_200_prompt_repro_v2/reports/prompt_comparison.csv"),
        "prompt_v1_vs_v2",
    )
    prompt_rows.extend(
        comparison_rows_from_csv(
            Path("data/runs/2026-06-14_policy_qa_200_policyaware_v1/reports/comparison_summary.csv"),
            "baseline_vs_policy_aware",
        )
    )
    write_csv(out_dir / "prompt_metrics.csv", prompt_rows)
    write_csv(
        out_dir / "drift_metrics.csv",
        drift_rows(Path("data/runs/2026-06-14_policy_qa_200_retrieval_token_overlap_v1/reports/drift_from_prompt_v2.json")),
    )
    print(f"Wrote Tableau exports to {out_dir}")


def main(db_path: str = "data/eval_store.db", out_dir: str = "tableau/exports") -> None:
    export_tableau_data(db_path=Path(db_path), out_dir=Path(out_dir))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export dashboard-ready CSV tables for Tableau.")
    parser.add_argument("--db-path", default="data/eval_store.db")
    parser.add_argument("--out-dir", default="tableau/exports")
    args = parser.parse_args()
    main(db_path=args.db_path, out_dir=args.out_dir)
