from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    return result.stdout.strip() or None


def add_lineage(
    run_dir: Path,
    policy_path: Path = Path("data/policies/generic_fintech_infosec_policy.md"),
    input_run_id: str | None = None,
    parent_run_id: str | None = None,
    generator_version: str = "policy_qa_balanced_v1",
) -> dict[str, Any]:
    run_json = run_dir / "run.json"
    if not run_json.exists():
        raise FileNotFoundError(f"Missing run.json: {run_json}")

    record = json.loads(run_json.read_text(encoding="utf-8"))
    retrieval = record.get("retrieval") or {}
    lineage = {
        "generator_version": generator_version,
        "evaluator_mode": record.get("evaluator_mode"),
        "retrieval_method": retrieval.get("method") or record.get("retrieval_method"),
        "policy_file": str(policy_path),
        "policy_file_hash": sha256_file(policy_path),
        "samples_hash": sha256_file(run_dir / "samples.jsonl"),
        "evals_hash": sha256_file(run_dir / "evals.jsonl"),
        "git_commit": git_commit(),
        "input_run_id": input_run_id,
        "parent_run_id": parent_run_id,
    }
    record["lineage"] = {k: v for k, v in lineage.items() if v is not None}
    run_json.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record["lineage"]


def main(
    run_dir: str,
    policy: str = "data/policies/generic_fintech_infosec_policy.md",
    input_run_id: str | None = None,
    parent_run_id: str | None = None,
    generator_version: str = "policy_qa_balanced_v1",
) -> None:
    lineage = add_lineage(
        Path(run_dir),
        policy_path=Path(policy),
        input_run_id=input_run_id,
        parent_run_id=parent_run_id,
        generator_version=generator_version,
    )
    print(json.dumps(lineage, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Stamp a run.json with reproducibility lineage metadata.")
    parser.add_argument("run_dir")
    parser.add_argument("--policy", default="data/policies/generic_fintech_infosec_policy.md")
    parser.add_argument("--input-run-id")
    parser.add_argument("--parent-run-id")
    parser.add_argument("--generator-version", default="policy_qa_balanced_v1")
    args = parser.parse_args()
    main(
        run_dir=args.run_dir,
        policy=args.policy,
        input_run_id=args.input_run_id,
        parent_run_id=args.parent_run_id,
        generator_version=args.generator_version,
    )
