from __future__ import annotations

import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VERDICTS = ["CORRECT", "PARTIALLY_CORRECT", "INCORRECT", "UNUSABLE"]
SEVERITIES = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
CATEGORIES = [
    "FORMAT_VIOLATION",
    "HALLUCINATION",
    "INSTRUCTION_MISS",
    "VAGUE",
    "OVERCONFIDENT",
    "OFF_TOPIC",
    "OTHER",
]

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def read_jsonl(path:Path) -> list[dict[str, Any]]:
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

def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False)+ "\n")

def index_by(rows: list[dict[str, Any]], key:str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        if key in r:
            out[str(r[key])] = r
    return out

def prompt_choice(title: str, options: list[str]) -> str:
    print(f"\n{title}")
    for i, opt in enumerate(options, start=1):
        print(f"  [{i}] {opt}")
    while True:
        raw = input("Select option number: ").strip()
        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(options):
                # Always return a plain string
                return str(options[idx - 1])
        print("Invalid choice. Try again.")


def prompt_float(title: str, default: float=0.8) -> float:
    print(f"\n{title} (0.0 to 1.0). Press Enter for default={default}.")
    while True:
        raw = input("Value: ").strip()
        if raw == "":
            return float(default)
        try:
            v = float(raw)
            if 0.0 <= v <= 1.0:
                return v
        except ValueError:
            pass
        print("Invalid number. Try again.")

def print_item(sample: dict[str, Any], ev: dict[str, Any]) -> None:
    print("\n"+"="* 88)
    print(f"sample_id: {sample.get('sample_id')} | run_id: {sample.get('run_id')}")
    print("-" * 88)

    user_prompt = ((sample.get("input") or {}).get("user_prompt")) or ""
    sys_inst = ((sample.get("input") or {}).get("system_instructions")) or ""
    output_text = ((sample.get("model_output") or {}).get("raw_text")) or ""

    print("USER PROMPT:")
    print(user_prompt)
    print("\nSYSTEM INSTRUCTIONS:")
    print(sys_inst)

    print("\nMODEL OUTPUT:")
    print(output_text)

    metrics = ev.get("metrics") or {}
    fmt = metrics.get("format") or {}
    length = metrics.get("length") or {}
    overlap = metrics.get("extractive_overlap")
    score = ev.get("quality_score")

    print("\n--- AUTOMATED EVAL ---")
    print(f"decision: {ev.get('decision')} | quality_score: {score}")
    print(f"flags: {ev.get('flags', [])}")
    print(f"format.is_valid: {fmt.get('is_valid')} | missing_keys: {fmt.get('missing_keys')} | error: {fmt.get('error')}")
    print(f"length: expected={length.get('expected_tokens')} actual={length.get('actual_tokens')} dev_pct={length.get('deviation_pct')}")
    print(f"extractive_overlap: {overlap}")
    print("-" * 88)

def load_reviewed_sample_ids(reviews_path: Path) -> set[str]:
    reviewed = set()
    for r in read_jsonl(reviews_path):
        sid = r.get("sample_id")
        if sid:
            reviewed.add(str(sid))
    return reviewed

def prompt_multi_choice(title: str, options: list[str]) -> list[str]:
    print(f"\n{title}")
    for i, opt in enumerate(options, start=1):
        print(f"  [{i}] {opt}")
    print("Enter comma-separated numbers (e.g., 1,3). Press Enter for none.")
    while True:
        raw = input("Select: ").strip()
        if raw == "":
            return []
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if all(p.isdigit() for p in parts):
            idxs = [int(p) for p in parts]
            if all(1 <= i <= len(options) for i in idxs):
                # de-dup, preserve order
                seen = set()
                selected = []
                for i in idxs:
                    opt = options[i - 1]
                    if opt not in seen:
                        selected.append(opt)
                        seen.add(opt)
                return selected
        print("Invalid input. Try again.")

def main(run_dir: str, reviewer_id: str = 'reviewer') -> None:
    run_path = Path(run_dir)
    samples_path = run_path / "samples.jsonl"
    evals_path = run_path / "evals.jsonl"
    reviews_path = run_path / "reviews.jsonl"

    if not samples_path.exists():
        raise FileNotFoundError(f"Missing samples.jsonl at: {samples_path}")
    if not evals_path.exists():
        raise FileNotFoundError(f"Missing evals.jsonl at: {evals_path}")
    samples = read_jsonl(samples_path)
    evals = read_jsonl(evals_path)

    sample_by_id = index_by(samples, "sample_id")
    eval_by_id = index_by(evals, "sample_id")

    reviewed_ids = load_reviewed_sample_ids(reviews_path)

    queue_ids = [
        sid for sid, ev in eval_by_id.items()
        if ev.get("decision") == "NEEDS_REVIEW" and sid not in reviewed_ids
    ]

    print(f"\nRun: {run_path.name}")
    print(f"Total evals: {len(evals)}")
    print(f"NEEDS_REVIEW remaining: {len(queue_ids)}")
    print(f"Already reviewed: {len(reviewed_ids)}")
    print(f"Reviews file: {reviews_path}\n")

    if not queue_ids:
        print("Nothing to review. Exiting.")
        return

    stats_verdict = Counter()
    stats_category = Counter()

    for idx, sid in enumerate(queue_ids, start=1):
        sample = sample_by_id.get(sid)
        ev = eval_by_id.get(sid)

        if sample is None or ev is None:
            continue

        print(f"\nItem {idx}/{len(queue_ids)}")
        print_item(sample, ev)

        action = input("Action: [Enter]=label  [s]=skip  [q]=quit : ").strip().lower()
        if action == "q":
            print("Quitting review session.")
            break
        if action == "s":
            continue

        started_at = now_iso()
        t0 = time.time()

        verdict = prompt_choice("Choose verdict", VERDICTS)
        

        # If it's correct, don't waste reviewer time on categories
        if verdict == "CORRECT":
            print(verdict)
            severity = "LOW"
            categories = []
            confidence = prompt_float("Your confidence", default=0.9)

        elif verdict == "PARTIALLY_CORRECT":
            print(verdict, "PC")
            severity = prompt_choice("Choose severity", ["LOW", "MEDIUM"])
            categories = prompt_multi_choice("Choose categories (optional)", CATEGORIES)
            confidence = prompt_float("Your confidence", default=0.8)

        else:
            # INCORRECT or UNUSABLE
            print(verdict, "IC")
            severity = prompt_choice("Choose severity", SEVERITIES)
            categories = prompt_multi_choice("Choose categories (recommended)", CATEGORIES)
            confidence = prompt_float("Your confidence", default=0.8)


        if verdict == "CORRECT":
            comment = ""
            evidence_span = ""
        else:
            comment = input("\nOptional comment (press Enter to skip): ").strip()
            evidence_span = input("Optional evidence span / quote (press Enter to skip): ").strip()


        completed_at = now_iso()
        _ = time.time() - t0

        review_id = f"r_{run_path.name}_{sid}"

        review_record = {
            "review_id": review_id,
            "run_id": run_path.name,
            "sample_id": sid,
            "reviewer": {"id": reviewer_id, "role": "human"},
            "timestamps": {"created_at": started_at, "completed_at": completed_at},
            "human_label": {
                "verdict": verdict,
                "severity": severity,
                "categories": categories,
                "confidence": confidence,
            },
            "notes": {"comment": comment, "evidence_span": evidence_span},
            "automation_snapshot": {
                "decision": ev.get("decision"),
                "decision_reasons": ev.get("decision_reasons", []),
                "quality_score": ev.get("quality_score"),
                "flags": ev.get("flags", []),
            },
        }

        append_jsonl(reviews_path, review_record)

        stats_verdict[verdict] += 1
        for c in categories:
            stats_category[c] += 1

        print(f"\nSaved review → {reviews_path}")
        print(f"Verdict: {verdict} | Severity: {severity} | Categories: {categories}\n")

    if stats_verdict:
        print("\n=== SESSION SUMMARY ===")
        print("Verdicts:", dict(stats_verdict))
        print("Top categories:", stats_category.most_common(10))
        print(f"Reviews file: {reviews_path}\n")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m src.review_cli <run_dir> [reviewer_id]")
    run_dir = sys.argv[1]
    reviewer_id = sys.argv[2] if len(sys.argv) >= 3 else "reviewer"
    main(run_dir, reviewer_id=reviewer_id)
                                                                       