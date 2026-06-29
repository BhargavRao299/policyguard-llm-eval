from __future__ import annotations

import json
import time
from contextlib import redirect_stdout
from pathlib import Path

from src.data_quality_report import build_data_quality_summary
from src.add_lineage_metadata import add_lineage
from src.generate_samples import main_policy_qa
from src.load_run_to_sqlite import load_run
from src.policy_report import main as policy_report_main
from src.retrieve_policy import apply_retrieval_to_sample
from src.retrieve_policy import read_policy_sections
from src.run_eval import main as run_eval_main
from src.run_eval import read_jsonl
from src.run_eval import write_jsonl
from src.validation import raise_for_validation_issues
from src.validation import validate_samples


def run_pipeline(
    run_id: str,
    num_samples: int,
    seed: int,
    mode: str,
    policy_path: Path,
    top_k: int,
    retrieval_method: str,
    sqlite_path: Path | None,
) -> None:
    started = time.perf_counter()
    run_dir = Path("data/runs") / run_id

    main_policy_qa(run_id=run_id, n=num_samples, seed=seed)
    run_json_path = run_dir / "run.json"
    run_record = json.loads(run_json_path.read_text(encoding="utf-8"))
    run_record["evaluator_mode"] = mode
    run_record["retrieval"] = {
        "method": retrieval_method,
        "top_k": top_k,
        "requested_retrieval_quality": "full_match",
    }
    run_json_path.write_text(json.dumps(run_record, indent=2), encoding="utf-8")

    samples_path = run_dir / "samples.jsonl"
    samples = read_jsonl(samples_path)
    raise_for_validation_issues(validate_samples(samples))

    sections = read_policy_sections(policy_path)
    retrieved_samples = [
        apply_retrieval_to_sample(
            sample,
            sections,
            top_k=top_k,
            retrieval_quality="full_match",
            method=retrieval_method,
        )
        for sample in samples
    ]
    write_jsonl(samples_path, retrieved_samples)
    raise_for_validation_issues(validate_samples(retrieved_samples))
    add_lineage(run_dir, policy_path=policy_path, generator_version="policy_qa_balanced_v1")

    run_eval_main(str(run_dir), mode=mode)
    add_lineage(run_dir, policy_path=policy_path, generator_version="policy_qa_balanced_v1")

    reports_dir = run_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "policy_report.txt").open("w", encoding="utf-8") as f:
        with redirect_stdout(f):
            policy_report_main(
                str(run_dir),
                json_out=str(reports_dir / "policy_report.json"),
                csv_out=str(reports_dir / "policy_summary.csv"),
            )

    dq_summary = build_data_quality_summary(run_dir)
    (reports_dir / "data_quality_report.json").write_text(json.dumps(dq_summary, indent=2), encoding="utf-8")

    if sqlite_path is not None:
        load_run(run_dir, sqlite_path)

    elapsed = round(time.perf_counter() - started, 3)
    manifest = {
        "run_id": run_id,
        "num_samples": num_samples,
        "seed": seed,
        "mode": mode,
        "top_k": top_k,
        "sqlite_path": str(sqlite_path) if sqlite_path else None,
        "elapsed_seconds": elapsed,
        "records": {
            "samples": len(retrieved_samples),
            "evals": len(read_jsonl(run_dir / "evals.jsonl")),
            "validation_issues": len(validate_samples(retrieved_samples)),
        },
    }
    (reports_dir / "pipeline_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run the local policy QA evaluation pipeline.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--num-samples", type=int, default=200)
    parser.add_argument("--mode", choices=["baseline", "policy-aware"], default="policy-aware")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--policy", type=Path, default=Path("data/policies/generic_fintech_infosec_policy.md"))
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--retrieval-method", choices=["token_overlap", "tfidf"], default="token_overlap")
    parser.add_argument("--sqlite-path", type=Path)
    args = parser.parse_args()

    run_pipeline(
        run_id=args.run_id,
        num_samples=args.num_samples,
        seed=args.seed,
        mode=args.mode,
        policy_path=args.policy,
        top_k=args.top_k,
        retrieval_method=args.retrieval_method,
        sqlite_path=args.sqlite_path,
    )


if __name__ == "__main__":
    main()
