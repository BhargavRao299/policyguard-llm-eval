from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.generate_samples import TASK_SCHEMAS
from src.validation import raise_for_validation_issues
from src.validation import validate_samples


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def split_points(value: str) -> list[str]:
    points = [part.strip() for part in value.replace("|", ";").split(";")]
    return [point for point in points if point]


def import_csv(csv_path: Path, run_dir: Path) -> list[dict[str, Any]]:
    run_id = run_dir.name
    samples: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for index, row in enumerate(reader, start=1):
            policy_section = (row.get("policy_section") or "UNKNOWN").strip()
            context = (row.get("retrieved_context") or "").strip()
            if not context:
                context = f"Policy section: {policy_section}"
            required_points = split_points(row.get("required_policy_points") or "")
            if not required_points:
                required_points = [row.get("reference_answer") or row.get("model_output") or "Answer should follow the named policy section."]

            sample = {
                "sample_id": row.get("sample_id") or f"imported_policy_qa_{index:04d}",
                "run_id": run_id,
                "task_type": "policy_qa",
                "input": {
                    "user_prompt": row["question"],
                    "system_instructions": TASK_SCHEMAS["policy_qa_text"]["system"],
                    "policy_source": row.get("policy_source") or "external_csv",
                    "retrieved_context": [
                        {
                            "section": policy_section,
                            "text": context,
                        }
                    ],
                },
                "expected": {
                    "reference_answer": row.get("reference_answer") or row["model_output"],
                    "expected_format": {
                        "type": "text",
                        "required_keys": [],
                    },
                    "expected_length_tokens": int(row.get("expected_length_tokens") or TASK_SCHEMAS["policy_qa_text"]["expected_length_tokens"]),
                    "required_policy_points": required_points,
                    "risk_level": (row.get("risk_level") or "high").strip().lower(),
                    "citation_required": (row.get("citation_required") or "true").strip().lower() != "false",
                },
                "model_output": {"raw_text": row["model_output"]},
                "gold_review_label": row["gold_review_label"].strip().upper(),
                "expected_decision": row["expected_decision"].strip().upper(),
                "retrieval_quality": (row.get("retrieval_quality") or "full_match").strip(),
                "synthetic_metadata": {
                    "scenario_id": row.get("scenario_id") or "external_import",
                    "schema_name": "policy_qa_text",
                    "answer_type": row.get("answer_type") or "external",
                    "injected_outcome": row.get("answer_type") or "external",
                    "dataset_version": "imported_policy_qa_csv_v1",
                    "policy_section": policy_section,
                },
            }
            samples.append(sample)

    raise_for_validation_issues(validate_samples(samples))
    return samples


def write_run(csv_path: Path, run_dir: Path) -> None:
    samples = import_csv(csv_path, run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    run_record = {
        "run_id": run_dir.name,
        "created_at": now_iso(),
        "description": "Imported policy QA examples from CSV.",
        "model": {"provider": "external", "name": "imported_outputs", "temperature": None},
        "prompt_version": "external",
        "evaluator_version": "v1",
        "task_type": "policy_qa",
        "num_samples": len(samples),
        "dataset": {
            "name": "imported_policy_qa_csv",
            "split": "external",
            "source_csv": str(csv_path),
            "dataset_version": "imported_policy_qa_csv_v1",
        },
    }
    (run_dir / "run.json").write_text(json.dumps(run_record, indent=2), encoding="utf-8")
    with (run_dir / "samples.jsonl").open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(f"Imported {len(samples)} samples into {run_dir}")


def main(csv_path: str, run_dir: str) -> None:
    write_run(Path(csv_path), Path(run_dir))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Import external policy QA examples from CSV.")
    parser.add_argument("csv_path")
    parser.add_argument("run_dir")
    args = parser.parse_args()
    main(args.csv_path, args.run_dir)
