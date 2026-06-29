from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from src.metrics import EVALUATOR_MODES, evaluate_sample
from src.validation import raise_for_validation_issues, validate_samples

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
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

def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def summarize_evals(evals: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(evals)
    if n == 0:
        return {"num_samples": 0}
    
    scores = [e.get("quality_score", 0.0) for e in evals]
    avg_score = sum(scores) / n

    format_fail = 0
    missing_key = 0
    parse_errors = 0

    flag_counts = Counter()
    decision_counts = Counter()

    for e in evals:
        fmt = (e.get("metrics") or {}).get("format") or {}
        if fmt.get("is_valid") is False:
            format_fail+=1
        if (fmt.get("missing_keys") or []) != []:
            missing_key+=1
        if (fmt.get("error") is not None):
            parse_errors+=1
        decision_counts[e.get("decision", "NEEDS_REVIEW")] +=1
        for flg in e.get("flags", []) or []:
            flag_counts[flg] +=1
        

    def pct(x: int) -> float:
        return round((x / n) * 100.0, 2)
    
    top_flags = flag_counts.most_common(10)

    summary_decisions = {k:round((v/n)* 100.0,2) for k,v in decision_counts.items()}

    return {
        "num_samples": n,
        "avg_quality_score": round(avg_score, 4),
        "format_fail_rate_pct": pct(format_fail),
        "missing_required_keys_rate_pct": pct(missing_key),
        "json_parse_error_rate_pct": pct(parse_errors),
        "decision_rate_pct": summary_decisions,
        "top_flags": top_flags,
        "evaluator_mode": evals[0].get("evaluator_mode", "unknown"),
    }


def main(run_dir: str, mode: str = "policy-aware") -> None:
    if mode not in EVALUATOR_MODES:
        raise ValueError(f"mode must be one of {sorted(EVALUATOR_MODES)}, got {mode!r}")

    run_path = Path(run_dir)
    samples_path = run_path / "samples.jsonl"
    evals_path = run_path / "evals.jsonl"

    if not samples_path.exists():
        raise FileNotFoundError(f"Missing samples.jsonl at: {samples_path}")
    
    samples = read_jsonl(samples_path)
    raise_for_validation_issues(validate_samples(samples))
    evals = [evaluate_sample(s, mode=mode) for s in samples]

    write_jsonl(evals_path, evals)

    summary = summarize_evals(evals)
    print("\n=== EVAL SUMMARY ===")
    for k,v in summary.items():
        print(f"{k}: {v}")
    print(f"\nWrote: {evals_path} ({len(evals)} rows)\n")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate samples and write evals.jsonl.")
    parser.add_argument("run_dir")
    parser.add_argument("--mode", choices=sorted(EVALUATOR_MODES), default="policy-aware")
    args = parser.parse_args()

    main(args.run_dir, mode=args.mode)
