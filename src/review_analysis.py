from __future__ import annotations

import json
from collections import Counter, defaultdict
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

def index_by(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        if key in r:
            out[str(r[key])] = r
    return out

def verdict_accept(verdict: str) -> bool:
    return verdict in {"CORRECT", "PARTIALLY_CORRECT"}

def main(run_dir: str) -> None:
    run_path = Path(run_dir)
    evals_path = run_path / "evals.jsonl"
    reviews_path = run_path / "reviews.jsonl"

    evals = read_jsonl(evals_path)
    reviews = read_jsonl(reviews_path)

    if not evals:
        raise FileNotFoundError(f"Missing or empty evals.jsonl: {evals_path}")
    if not reviews:
        raise FileNotFoundError(f"Missing or empty reviews.jsonl: {reviews_path}")
    
    eval_by_id = index_by(evals, "sample_id")

    n_reviews = 0
    n_accept = 0
    n_reject = 0

    verdict_counts = Counter()
    category_counts = Counter()

    flag_accept = Counter()
    flag_reject = Counter()

    reviewed_non_queue = 0

    for r in reviews:
        sid = str(r.get("sample_id"))
        ev = eval_by_id.get(sid)
        if ev is None:
            continue

        n_reviews += 1
        verdict = (r.get("human_label") or {}).get("verdict", "UNKNOWN")
        verdict_counts[verdict] += 1

        cats = (r.get("human_label") or {}).get("categories", []) or []
        for c in cats:
            category_counts[c] += 1

        is_accept = verdict_accept(verdict)
        if is_accept:
            n_accept+=1
        else:
            n_reject+=1
        if ev.get("decision") != "NEEDS_REVIEW":
            reviewed_non_queue += 1

        flags = ev.get("flags", []) or []
        for flg in flags:
            if is_accept:
                flag_accept[flg] += 1
            else:
                flag_reject[flg] += 1

    # Compute “precision-like” signal for each flag: reject rate when present
    flag_reject_rate = []
    for flg in sorted(set(list(flag_accept.keys()) + list(flag_reject.keys()))):
        a = flag_accept[flg]
        b = flag_reject[flg]
        total = a + b
        rate = (b / total) if total else 0.0
        flag_reject_rate.append((flg, total, round(rate, 3)))

    flag_reject_rate.sort(key=lambda x: (x[2], x[1]), reverse=True)

    def pct(x: int, denom: int) -> float:
        return round((x / denom) * 100.0, 2) if denom else 0.0

    print("\n=== REVIEW ANALYSIS ===")
    print(f"run_id: {run_path.name}")
    print(f"reviews_analyzed: {n_reviews}")
    print(f"human_accept: {n_accept} ({pct(n_accept, n_reviews)}%)")
    print(f"human_reject: {n_reject} ({pct(n_reject, n_reviews)}%)")
    print(f"reviewed_not_in_queue: {reviewed_non_queue} ({pct(reviewed_non_queue, n_reviews)}%)")
    print("\nVerdicts:", dict(verdict_counts))
    print("\nTop categories:", category_counts.most_common(10))

    print("\nFlag rejection rates (flag, count, reject_rate):")
    for flg, count, rr in flag_reject_rate[:10]:
        print(f"  {flg:24s} count={count:3d} reject_rate={rr}")

    print(f"\nInputs: {evals_path} + {reviews_path}\n")


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m src.review_analysis <run_dir>")
    main(sys.argv[1])
