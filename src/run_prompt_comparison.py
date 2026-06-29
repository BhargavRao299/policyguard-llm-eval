from __future__ import annotations

import json
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from src.compare_runs import main as compare_runs_main
from src.policy_report import main as policy_report_main
from src.run_eval import main as run_eval_main
from src.run_eval import read_jsonl
from src.run_eval import write_jsonl
from src.validation import raise_for_validation_issues
from src.validation import validate_samples


PROMPT_V2_FIXABLE_TYPES = {
    "correct_missing_citation",
    "missing_policy_point",
}


def _load_run_record(source_run_dir: Path) -> dict[str, Any]:
    run_json = source_run_dir / "run.json"
    if run_json.exists():
        return json.loads(run_json.read_text(encoding="utf-8"))
    return {"run_id": source_run_dir.name}


def _policy_section(sample: dict[str, Any]) -> str:
    metadata = sample.get("synthetic_metadata") or {}
    section = metadata.get("policy_section")
    if section:
        return str(section)

    contexts = (sample.get("input") or {}).get("retrieved_context") or []
    if contexts and contexts[0].get("section"):
        return str(contexts[0]["section"])
    return "Unknown Policy Section"


def _reference_with_citation(sample: dict[str, Any]) -> str:
    reference = str((sample.get("expected") or {}).get("reference_answer") or "").strip()
    section = _policy_section(sample)
    if f"[{section}]" in reference:
        return reference
    return f"{reference} [{section}]"


def _sample_for_prompt_v1(sample: dict[str, Any], run_id: str) -> dict[str, Any]:
    out = dict(sample)
    out["run_id"] = run_id
    return out


def _sample_for_prompt_v2(sample: dict[str, Any], run_id: str) -> dict[str, Any]:
    out = dict(sample)
    out["run_id"] = run_id

    metadata = dict(out.get("synthetic_metadata") or {})
    answer_type = str(metadata.get("answer_type") or "")

    if answer_type in PROMPT_V2_FIXABLE_TYPES:
        out["model_output"] = {"raw_text": _reference_with_citation(out)}
        out["gold_review_label"] = "CORRECT"
        out["expected_decision"] = "PASS"
        metadata["answer_type"] = f"prompt_v2_corrected_{answer_type}"
        metadata["injected_outcome"] = f"prompt_v2_corrected_{answer_type}"
    elif answer_type == "correct_grounded":
        out["model_output"] = {"raw_text": _reference_with_citation(out)}

    out["synthetic_metadata"] = metadata
    return out


def _write_run(run_dir: Path, run_record: dict[str, Any], samples: list[dict[str, Any]]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(json.dumps(run_record, indent=2), encoding="utf-8")
    write_jsonl(run_dir / "samples.jsonl", samples)


def _build_run_record(
    source_run_dir: Path,
    source_record: dict[str, Any],
    run_id: str,
    prompt_version: str,
    num_samples: int,
) -> dict[str, Any]:
    record = dict(source_record)
    record["run_id"] = run_id
    record["description"] = f"Simulated {prompt_version} policy QA outputs for prompt comparison."
    record["model"] = {
        "provider": "synthetic",
        "name": f"synthetic-{prompt_version}",
        "temperature": None,
    }
    record["prompt_version"] = prompt_version
    record["evaluator_mode"] = "policy-aware"
    record["task_type"] = "policy_qa"
    record["num_samples"] = num_samples
    record["dataset"] = {
        **dict(source_record.get("dataset") or {}),
        "source_samples": str(source_run_dir / "samples.jsonl"),
        "comparison_type": "prompt_variant",
    }
    return record


def _report_run(run_dir: Path) -> None:
    reports_dir = run_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "policy_report.txt").open("w", encoding="utf-8") as f:
        with redirect_stdout(f):
            policy_report_main(
                str(run_dir),
                json_out=str(reports_dir / "policy_report.json"),
                csv_out=str(reports_dir / "policy_summary.csv"),
            )


def run_prompt_comparison(
    source_run_dir: Path,
    prompt_v1_run_dir: Path,
    prompt_v2_run_dir: Path,
    mode: str = "policy-aware",
) -> None:
    source_samples = read_jsonl(source_run_dir / "samples.jsonl")
    raise_for_validation_issues(validate_samples(source_samples))

    source_record = _load_run_record(source_run_dir)
    prompt_v1_samples = [_sample_for_prompt_v1(sample, prompt_v1_run_dir.name) for sample in source_samples]
    prompt_v2_samples = [_sample_for_prompt_v2(sample, prompt_v2_run_dir.name) for sample in source_samples]
    raise_for_validation_issues(validate_samples(prompt_v1_samples))
    raise_for_validation_issues(validate_samples(prompt_v2_samples))

    _write_run(
        prompt_v1_run_dir,
        _build_run_record(source_run_dir, source_record, prompt_v1_run_dir.name, "prompt_v1", len(prompt_v1_samples)),
        prompt_v1_samples,
    )
    _write_run(
        prompt_v2_run_dir,
        _build_run_record(source_run_dir, source_record, prompt_v2_run_dir.name, "prompt_v2", len(prompt_v2_samples)),
        prompt_v2_samples,
    )

    run_eval_main(str(prompt_v1_run_dir), mode=mode)
    run_eval_main(str(prompt_v2_run_dir), mode=mode)
    _report_run(prompt_v1_run_dir)
    _report_run(prompt_v2_run_dir)

    comparison_txt = prompt_v2_run_dir / "prompt_v1_vs_v2.txt"
    comparison_json = prompt_v2_run_dir / "reports" / "prompt_comparison.json"
    comparison_csv = prompt_v2_run_dir / "reports" / "prompt_comparison.csv"
    with comparison_txt.open("w", encoding="utf-8") as f:
        with redirect_stdout(f):
            compare_runs_main(
                str(prompt_v1_run_dir),
                str(prompt_v2_run_dir),
                json_out=str(comparison_json),
                csv_out=str(comparison_csv),
            )

    print(f"Wrote prompt v1 run: {prompt_v1_run_dir}")
    print(f"Wrote prompt v2 run: {prompt_v2_run_dir}")
    print(f"Wrote comparison: {comparison_txt}")


def main(
    source_run_dir: str,
    prompt_v1_run_dir: str,
    prompt_v2_run_dir: str,
    mode: str = "policy-aware",
) -> None:
    run_prompt_comparison(
        source_run_dir=Path(source_run_dir),
        prompt_v1_run_dir=Path(prompt_v1_run_dir),
        prompt_v2_run_dir=Path(prompt_v2_run_dir),
        mode=mode,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Create and evaluate prompt v1/v2 policy QA comparison runs.")
    parser.add_argument("source_run_dir", help="Run directory containing the shared source samples.")
    parser.add_argument("prompt_v1_run_dir")
    parser.add_argument("prompt_v2_run_dir")
    parser.add_argument("--mode", choices=["baseline", "policy-aware"], default="policy-aware")
    args = parser.parse_args()
    main(
        source_run_dir=args.source_run_dir,
        prompt_v1_run_dir=args.prompt_v1_run_dir,
        prompt_v2_run_dir=args.prompt_v2_run_dir,
        mode=args.mode,
    )
