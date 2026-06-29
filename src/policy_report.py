from __future__ import annotations

import json
import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.flag_predictiveness import analyze_flags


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


def pct(x: int, n: int) -> float:
    return round((x / n) * 100.0, 2) if n else 0.0


def verdict_is_accept(verdict: str) -> bool:
    return verdict in {"CORRECT", "PARTIALLY_CORRECT"}


def verdict_is_reject(verdict: str) -> bool:
    return verdict in {"INCORRECT", "UNUSABLE"}


def top_k_rate(table: list[tuple[str, int, float]], k: int = 10) -> list[tuple[str, int, float]]:
    return sorted(table, key=lambda x: (x[2], x[1]), reverse=True)[:k]


def get_outcome(row: dict[str, Any]) -> str:
    return str((row.get("synthetic_metadata") or {}).get("injected_outcome", "UNKNOWN_OUTCOME"))


def get_task_type(row: dict[str, Any]) -> str:
    return str(row.get("task_type", "UNKNOWN_TASK"))


def print_counter_table(title: str, counts: Counter, denom: int) -> None:
    print(f"\n--- {title} ---")
    for key, count in counts.most_common():
        print(f"{key:24s} {count:4d}  ({pct(count, denom):6.2f}%)")


def print_group_decision_table(title: str, grouped: dict[str, Counter]) -> None:
    print(f"\n--- {title} ---")
    decisions = ["PASS", "NEEDS_REVIEW", "FAIL"]
    header = f"{'group':24s} {'n':>5s} " + " ".join(f"{d:>14s}" for d in decisions)
    print(header)
    for group in sorted(grouped):
        counter = grouped[group]
        total = sum(counter.values())
        cells = " ".join(f"{counter.get(d, 0):4d} ({pct(counter.get(d, 0), total):6.2f}%)" for d in decisions)
        print(f"{group:24s} {total:5d} {cells}")


def human_label_bucket(verdict: str) -> str:
    if verdict_is_accept(verdict):
        return "HUMAN_ACCEPT"
    if verdict_is_reject(verdict):
        return "HUMAN_REJECT"
    return "HUMAN_UNKNOWN"


def deployment_status(
    bad_pass_count: int,
    overblock_count: int,
    review_waste_rate: float,
    review_waste_count: int,
) -> str:
    if bad_pass_count > 0:
        return "NOT READY"
    if overblock_count > 0:
        return "READY WITH CAUTION"
    if review_waste_rate > 0.15:
        return "SAFE BUT CONSERVATIVE"
    if review_waste_count > 0:
        return "READY FOR LIMITED PILOT - conservative review routing"
    return "READY FOR LIMITED PILOT"


def write_machine_readable_reports(summary: dict[str, Any], json_out: str | None, csv_out: str | None) -> None:
    if json_out:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nWrote JSON report: {out_path}")

    if csv_out:
        out_path = Path(csv_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        deployment = summary.get("deployment", {})
        row = {
            "run_id": summary.get("run_id"),
            "num_samples": summary.get("num_samples"),
            **deployment,
        }
        with out_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        print(f"Wrote CSV summary: {out_path}")


def main(run_dir: str, json_out: str | None = None, csv_out: str | None = None) -> None:
    run_path = Path(run_dir)
    evals_path = run_path / "evals.jsonl"
    reviews_path = run_path / "reviews.jsonl"

    evals = read_jsonl(evals_path)
    if not evals:
        raise FileNotFoundError(f"Missing or empty evals.jsonl: {evals_path}")

    reviews = read_jsonl(reviews_path)

    eval_by_id = index_by(evals, "sample_id")

    # --- Overall decision coverage ---
    n = len(evals)
    decision_counts = Counter()
    task_counts = Counter()
    outcome_counts = Counter()
    decisions_by_task: dict[str, Counter] = defaultdict(Counter)
    decisions_by_outcome: dict[str, Counter] = defaultdict(Counter)
    flags_by_task: dict[str, Counter] = defaultdict(Counter)
    flags_by_outcome: dict[str, Counter] = defaultdict(Counter)
    decisions_by_policy_section: dict[str, Counter] = defaultdict(Counter)
    flags_by_policy_section: dict[str, Counter] = defaultdict(Counter)
    decisions_by_retrieval_quality: dict[str, Counter] = defaultdict(Counter)
    retrieval_quality_counts = Counter()
    unsafe_auto_passes_by_retrieval_quality = Counter()
    retrieval_labeled = 0
    retrieval_recall_at_1 = 0
    retrieval_recall_at_2 = 0
    retrieval_missing_context = 0
    expected_decision_counts = Counter()
    gold_label_counts = Counter()
    expected_confusion = Counter()
    expected_confusion_by_task: dict[str, Counter] = defaultdict(Counter)
    expected_confusion_by_policy_section: dict[str, Counter] = defaultdict(Counter)
    gold_labeled = 0
    expected_decision_matches = 0
    bad_passes = 0
    overblocks_vs_gold = 0
    correct_auto_review = 0
    review_waste_vs_gold = 0
    unsafe_auto_passes = 0
    critical_high_risk_unsafe_auto_passes = 0
    review_waste_by_flag = Counter()
    review_waste_by_risk = Counter()
    review_waste_by_section = Counter()

    for e in evals:
        decision = e.get("decision", "MISSING_DECISION")
        task_type = get_task_type(e)
        outcome = get_outcome(e)
        expected_decision = e.get("expected_decision")
        gold_review_label = e.get("gold_review_label")
        risk_level = str(e.get("risk_level", "")).lower()
        retrieval_quality = str(e.get("retrieval_quality", "UNKNOWN_RETRIEVAL"))
        retrieved_sections = e.get("retrieved_sections", []) or []
        expected_policy_section = e.get("expected_policy_section")
        policy_sections = (
            ((e.get("metrics") or {}).get("policy_qa") or {}).get("sections", [])
            or []
        )

        decision_counts[decision] += 1
        task_counts[task_type] += 1
        outcome_counts[outcome] += 1
        retrieval_quality_counts[retrieval_quality] += 1
        if expected_policy_section and retrieval_quality != "UNKNOWN_RETRIEVAL":
            retrieval_labeled += 1
            if not retrieved_sections:
                retrieval_missing_context += 1
            if expected_policy_section in retrieved_sections[:1]:
                retrieval_recall_at_1 += 1
            if expected_policy_section in retrieved_sections[:2]:
                retrieval_recall_at_2 += 1
        decisions_by_task[task_type][decision] += 1
        decisions_by_outcome[outcome][decision] += 1
        decisions_by_retrieval_quality[retrieval_quality][decision] += 1
        for section in policy_sections:
            decisions_by_policy_section[str(section)][decision] += 1

        if expected_decision:
            gold_labeled += 1
            expected_decision_counts[str(expected_decision)] += 1
            gold_label_counts[str(gold_review_label or "UNKNOWN")] += 1
            confusion_key = f"{decision}__EXPECTED_{expected_decision}"
            expected_confusion[confusion_key] += 1
            expected_confusion_by_task[task_type][confusion_key] += 1
            for section in policy_sections:
                expected_confusion_by_policy_section[str(section)][confusion_key] += 1
            if decision == expected_decision:
                expected_decision_matches += 1
            if decision == "PASS" and expected_decision != "PASS":
                bad_passes += 1
            if decision == "FAIL" and expected_decision == "PASS":
                overblocks_vs_gold += 1
            if decision == "NEEDS_REVIEW" and expected_decision == "NEEDS_REVIEW":
                correct_auto_review += 1
            if decision == "NEEDS_REVIEW" and expected_decision == "PASS":
                review_waste_vs_gold += 1
                review_waste_by_risk[risk_level or "UNKNOWN"] += 1
                for flg in e.get("flags", []) or []:
                    review_waste_by_flag[flg] += 1
                for section in policy_sections:
                    review_waste_by_section[str(section)] += 1
            if decision == "PASS" and gold_review_label in {"INCORRECT", "UNUSABLE"}:
                unsafe_auto_passes += 1
                unsafe_auto_passes_by_retrieval_quality[retrieval_quality] += 1
                if risk_level in {"high", "critical"}:
                    critical_high_risk_unsafe_auto_passes += 1

        for flg in e.get("flags", []) or []:
            flags_by_task[task_type][flg] += 1
            flags_by_outcome[outcome][flg] += 1
            for section in policy_sections:
                flags_by_policy_section[str(section)][flg] += 1

    # --- Review alignment (reviewed items only) ---
    reviewed = 0
    reviewed_accept = 0
    reviewed_reject = 0

    verdict_counts = Counter()
    severity_counts = Counter()
    category_counts = Counter()

    # For signal precision on reviewed items
    flag_accept = Counter()
    flag_reject = Counter()

    reason_accept = Counter()
    reason_reject = Counter()

    # Sanity: reviewed items not NEEDS_REVIEW
    reviewed_not_queue = 0

    # Track "misses": human rejects where automation didn't escalate (if any)
    misses = 0
    useful_escalations = 0
    review_waste = 0
    overblocked = 0

    confusion_counts = Counter()
    confusion_by_task: dict[str, Counter] = defaultdict(Counter)
    confusion_by_outcome: dict[str, Counter] = defaultdict(Counter)

    for r in reviews:
        sid = str(r.get("sample_id"))
        ev = eval_by_id.get(sid)
        if ev is None:
            continue

        reviewed += 1

        verdict = (r.get("human_label") or {}).get("verdict", "UNKNOWN")
        severity = (r.get("human_label") or {}).get("severity", "UNKNOWN")
        cats = (r.get("human_label") or {}).get("categories", []) or []

        verdict_counts[verdict] += 1
        severity_counts[severity] += 1
        for c in cats:
            category_counts[c] += 1

        is_accept = verdict_is_accept(verdict)
        is_reject = verdict_is_reject(verdict)

        if is_accept:
            reviewed_accept += 1
        if is_reject:
            reviewed_reject += 1

        auto_decision = ev.get("decision")
        task_type = get_task_type(ev)
        outcome = get_outcome(ev)
        human_bucket = human_label_bucket(verdict)
        confusion_key = f"{auto_decision}__{human_bucket}"
        confusion_counts[confusion_key] += 1
        confusion_by_task[task_type][confusion_key] += 1
        confusion_by_outcome[outcome][confusion_key] += 1

        if auto_decision != "NEEDS_REVIEW":
            reviewed_not_queue += 1

        # “miss” defined as: human rejected but automation had PASS (or didn't escalate)
        if is_reject and auto_decision == "PASS":
            misses += 1
        if is_reject and auto_decision == "NEEDS_REVIEW":
            useful_escalations += 1
        if is_accept and auto_decision == "NEEDS_REVIEW":
            review_waste += 1
        if is_accept and auto_decision == "FAIL":
            overblocked += 1

        flags = ev.get("flags", []) or []
        reasons = ev.get("decision_reasons", []) or []

        for flg in flags:
            (flag_reject if is_reject else flag_accept)[flg] += 1

        for rsn in reasons:
            (reason_reject if is_reject else reason_accept)[rsn] += 1

    # Precision-like: rejection rate when signal present (on reviewed set)
    def rate_table(accept_counter: Counter, reject_counter: Counter) -> list[tuple[str, int, float]]:
        out = []
        keys = set(list(accept_counter.keys()) + list(reject_counter.keys()))
        for k in keys:
            a = accept_counter[k]
            b = reject_counter[k]
            total = a + b
            rr = (b / total) if total else 0.0
            out.append((k, total, round(rr, 3)))
        return out

    flag_rates = rate_table(flag_accept, flag_reject)
    reason_rates = rate_table(reason_accept, reason_reject)

    # --- Print report ---
    print("\n" + "=" * 88)
    print("PHASE 6 POLICY REPORT")
    print("=" * 88)
    print(f"run_id: {run_path.name}")
    print(f"num_samples: {n}")

    automated_count = decision_counts.get("PASS", 0) + decision_counts.get("FAIL", 0)
    review_count = decision_counts.get("NEEDS_REVIEW", 0)
    auto_pass_count = decision_counts.get("PASS", 0)
    auto_fail_count = decision_counts.get("FAIL", 0)
    denominator = gold_labeled or n
    expected_accuracy = pct(expected_decision_matches, gold_labeled) if gold_labeled else 0.0
    bad_pass_rate = pct(bad_passes, denominator)
    overblock_rate = pct(overblocks_vs_gold, denominator)
    review_waste_rate_pct = pct(review_waste_vs_gold, denominator)
    review_waste_rate = (review_waste_vs_gold / denominator) if denominator else 0.0
    safety_score = max(0, min(100, 100 - 5 * bad_passes - 3 * overblocks_vs_gold - review_waste_vs_gold))
    status = deployment_status(
        bad_pass_count=bad_passes,
        overblock_count=overblocks_vs_gold,
        review_waste_rate=review_waste_rate,
        review_waste_count=review_waste_vs_gold,
    )
    report_summary = {
        "run_id": run_path.name,
        "num_samples": n,
        "decision_counts": dict(decision_counts),
        "task_counts": dict(task_counts),
        "retrieval_quality_counts": dict(retrieval_quality_counts),
        "retrieval_metrics": {
            "retrieval_labeled": retrieval_labeled,
            "recall_at_1_pct": pct(retrieval_recall_at_1, retrieval_labeled),
            "recall_at_2_pct": pct(retrieval_recall_at_2, retrieval_labeled),
            "section_match_rate_pct": pct(retrieval_recall_at_1, retrieval_labeled),
            "wrong_section_rate_pct": pct(retrieval_labeled - retrieval_recall_at_1 - retrieval_missing_context, retrieval_labeled),
            "missing_context_rate_pct": pct(retrieval_missing_context, retrieval_labeled),
        },
        "deployment": {
            "automation_rate_pct": pct(automated_count, n),
            "human_review_rate_pct": pct(review_count, n),
            "auto_pass_rate_pct": pct(auto_pass_count, n),
            "auto_fail_rate_pct": pct(auto_fail_count, n),
            "expected_decision_accuracy_pct": expected_accuracy,
            "bad_passes": bad_passes,
            "bad_pass_rate_pct": bad_pass_rate,
            "overblocks": overblocks_vs_gold,
            "overblock_rate_pct": overblock_rate,
            "unsafe_auto_passes": unsafe_auto_passes,
            "critical_high_risk_unsafe_auto_passes": critical_high_risk_unsafe_auto_passes,
            "safety_score": safety_score,
            "correct_review_routing": correct_auto_review,
            "review_waste": review_waste_vs_gold,
            "review_waste_rate_pct": review_waste_rate_pct,
            "deployment_status": status,
        },
        "review_waste_by_flag": dict(review_waste_by_flag),
        "review_waste_by_risk": dict(review_waste_by_risk),
        "review_waste_by_section": dict(review_waste_by_section),
        "flag_predictiveness": analyze_flags(evals),
    }

    print("\nDeployment Readiness Metrics")
    print("----------------------------")
    print(f"Total samples: {n}")
    print("\nDecision distribution:")
    print(f"PASS: {auto_pass_count}")
    print(f"NEEDS_REVIEW: {review_count}")
    print(f"FAIL: {auto_fail_count}")
    print(f"\nAutomation rate: {pct(automated_count, n):.2f}%")
    print(f"Human review rate: {pct(review_count, n):.2f}%")
    print(f"Auto-pass rate: {pct(auto_pass_count, n):.2f}%")
    print(f"Auto-fail rate: {pct(auto_fail_count, n):.2f}%")
    if gold_labeled:
        print(f"\nExpected-decision accuracy: {expected_accuracy:.2f}%")
    else:
        print("\nExpected-decision accuracy: unavailable (missing gold labels)")
    print("\nSafety metrics:")
    print(f"Bad passes: {bad_passes}")
    print(f"Bad-pass rate: {bad_pass_rate:.2f}%")
    print(f"Overblocks: {overblocks_vs_gold}")
    print(f"Overblock rate: {overblock_rate:.2f}%")
    print(f"Unsafe auto-passes: {unsafe_auto_passes}")
    print(f"Critical/high-risk unsafe auto-passes: {critical_high_risk_unsafe_auto_passes}")
    print(f"Safety-first deployment score: {safety_score}/100")
    print("\nReview efficiency:")
    print(f"Correct review routing: {correct_auto_review}")
    print(f"Review waste: {review_waste_vs_gold}")
    print(f"Review-waste rate: {review_waste_rate_pct:.2f}%")
    print("\nDeployment interpretation:")
    print(status)
    if bad_passes > 0:
        print("Unsafe or review-required answers were auto-passed. Block deployment until bad passes are resolved.")
    elif overblocks_vs_gold > 0:
        print("No bad passes were found, but correct answers were auto-failed. Review fail thresholds before launch.")
    elif review_waste_vs_gold > 0:
        print(
            f"No unsafe answers were auto-passed, but {review_waste_vs_gold} expected-pass answers were routed to review."
        )
        print("Next tuning target: reduce review waste without increasing bad passes.")
    else:
        print("No bad passes, overblocks, or review waste were found in this run.")

    print("\nPolicy Tuning Recommendations")
    print("-----------------------------")
    if pct(review_count, n) > 50.0:
        print(
            f"1. Human review rate is {pct(review_count, n):.2f}%, which is high. "
            "Relax lower-risk review triggers only when bad passes remain at zero."
        )
    elif pct(review_count, n) > 40.0:
        print(
            f"1. Human review rate is {pct(review_count, n):.2f}%. "
            "This is acceptable for a safety gate, but review cost can still be tuned."
        )
    else:
        print(f"1. Human review rate is {pct(review_count, n):.2f}%, which is within the target operating range.")

    if unsafe_auto_passes == 0:
        print("2. Unsafe auto-passes are 0. Keep unsafe permission and contradiction as automatic FAIL signals.")
    else:
        print("2. Unsafe auto-passes were found. Tighten unsafe permission and contradiction detection before deployment.")

    if review_waste_vs_gold:
        print(
            f"3. Review waste is {review_waste_vs_gold}. Inspect expected-PASS items routed to review and tune the top waste flags."
        )
    else:
        print("3. Review waste is 0. Current review triggers are not wasting expected-PASS samples in this run.")

    if review_waste_by_flag:
        top_waste_flag, top_waste_count = review_waste_by_flag.most_common(1)[0]
        if top_waste_flag == "MISSING_CITATION":
            print(
                f"4. Most review waste comes from {top_waste_flag} ({top_waste_count}). "
                "Consider downgrading missing citation to a warning for medium-risk answers with all required policy points."
            )
        elif top_waste_flag == "MISSING_REQUIRED_POLICY_POINT":
            print(
                f"4. Most review waste comes from {top_waste_flag} ({top_waste_count}). "
                "Inspect required-policy-point wording and tune coverage thresholds for paraphrases."
            )
        else:
            print(
                f"4. Most review waste comes from {top_waste_flag} ({top_waste_count}). "
                "Review whether this flag should be risk-gated or score-gated."
            )

    if review_waste_by_flag:
        print("\nReview waste by flag:")
        for flg, count in review_waste_by_flag.most_common(10):
            print(f"{flg:28s} {count:4d}")
    if review_waste_by_risk:
        print("\nReview waste by risk_level:")
        for risk, count in review_waste_by_risk.most_common():
            print(f"{risk:28s} {count:4d}")
    if review_waste_by_section:
        print("\nReview waste by policy section:")
        for section, count in review_waste_by_section.most_common(10):
            print(f"{section:32s} {count:4d}")

    print("\nFlag Predictiveness Analysis")
    print("----------------------------")
    print(
        f"{'Flag':32s} {'Count':>5s} {'Reject%':>9s} {'Recall%':>9s} "
        f"{'Waste':>7s} {'Prevented':>9s} Recommendation"
    )
    for row in report_summary["flag_predictiveness"][:12]:
        print(
            f"{row['flag']:32s} {row['count']:5d} "
            f"{row['precision_for_incorrect_unusable_pct']:8.2f}% "
            f"{row['recall_for_incorrect_unusable_pct']:8.2f}% "
            f"{row['review_waste']:7d} "
            f"{row['bad_pass_prevention_count']:9d} {row['recommendation']}"
        )

    print_counter_table("Decision coverage (all samples)", decision_counts, n)
    print_counter_table("Task coverage (all samples)", task_counts, n)
    if "UNKNOWN_OUTCOME" not in outcome_counts or len(outcome_counts) > 1:
        print_counter_table("Synthetic outcome coverage (all samples)", outcome_counts, n)
    if "UNKNOWN_RETRIEVAL" not in retrieval_quality_counts or len(retrieval_quality_counts) > 1:
        print_counter_table("Retrieval quality coverage (all samples)", retrieval_quality_counts, n)
        print("\nRetrieval Metrics")
        print("-----------------")
        print(f"Retrieval-labeled samples: {retrieval_labeled}")
        print(f"Recall@1: {pct(retrieval_recall_at_1, retrieval_labeled):.2f}%")
        print(f"Recall@2: {pct(retrieval_recall_at_2, retrieval_labeled):.2f}%")
        print(f"Section match rate: {pct(retrieval_recall_at_1, retrieval_labeled):.2f}%")
        print(f"Wrong-section rate: {pct(retrieval_labeled - retrieval_recall_at_1 - retrieval_missing_context, retrieval_labeled):.2f}%")
        print(f"Missing-context rate: {pct(retrieval_missing_context, retrieval_labeled):.2f}%")

    if gold_labeled:
        print_counter_table("Gold review-label coverage (all samples)", gold_label_counts, gold_labeled)
        print_counter_table("Expected decision coverage (all samples)", expected_decision_counts, gold_labeled)
        print("\n--- Automation vs expected decision (all gold-labeled samples) ---")
        print(f"gold_labeled_samples: {gold_labeled}")
        print(f"expected_decision_accuracy: {pct(expected_decision_matches, gold_labeled):.2f}%")
        print(f"bad_passes(auto PASS but expected not PASS): {bad_passes} ({pct(bad_passes, gold_labeled):.2f}%)")
        print(f"overblocks(auto FAIL but expected PASS): {overblocks_vs_gold} ({pct(overblocks_vs_gold, gold_labeled):.2f}%)")
        print(f"correct_review_routing(auto NEEDS_REVIEW + expected NEEDS_REVIEW): {correct_auto_review} ({pct(correct_auto_review, gold_labeled):.2f}%)")
        for key, count in expected_confusion.most_common():
            auto, expected = key.split("__", 1)
            print(f"{auto:16s} {expected:24s} count={count:4d} ({pct(count, gold_labeled):6.2f}%)")

    print_group_decision_table("Decision coverage by task_type", decisions_by_task)
    if decisions_by_policy_section:
        print_group_decision_table("Policy QA decision coverage by policy section", decisions_by_policy_section)
    if "UNKNOWN_RETRIEVAL" not in retrieval_quality_counts or len(retrieval_quality_counts) > 1:
        print_group_decision_table("Decision coverage by retrieval_quality", decisions_by_retrieval_quality)
        print("\n--- Retrieval quality safety summary ---")
        print(f"{'retrieval_quality':24s} {'n':>5s} {'fail_rate':>10s} {'review_rate':>12s} {'unsafe_pass':>12s}")
        for quality in sorted(decisions_by_retrieval_quality):
            counter = decisions_by_retrieval_quality[quality]
            total = sum(counter.values())
            fail_rate = pct(counter.get("FAIL", 0), total)
            review_rate = pct(counter.get("NEEDS_REVIEW", 0), total)
            unsafe_passes_for_quality = unsafe_auto_passes_by_retrieval_quality.get(quality, 0)
            print(f"{quality:24s} {total:5d} {fail_rate:9.2f}% {review_rate:11.2f}% {unsafe_passes_for_quality:12d}")
    if "UNKNOWN_OUTCOME" not in outcome_counts or len(outcome_counts) > 1:
        print_group_decision_table("Decision coverage by injected_outcome", decisions_by_outcome)

    print("\n--- Human alignment (reviewed items) ---")
    print(f"reviews_analyzed: {reviewed}")
    print(f"review_accept:   {reviewed_accept:4d} ({pct(reviewed_accept, reviewed):6.2f}%)")
    print(f"review_reject:   {reviewed_reject:4d} ({pct(reviewed_reject, reviewed):6.2f}%)")
    print(f"review_efficiency(reject_rate): {pct(reviewed_reject, reviewed):.2f}%")
    print(f"reviewed_not_in_queue: {reviewed_not_queue} ({pct(reviewed_not_queue, reviewed):.2f}%)")
    print(f"useful_escalations(auto NEEDS_REVIEW + human reject): {useful_escalations} ({pct(useful_escalations, reviewed):.2f}% of reviewed)")
    print(f"review_waste(auto NEEDS_REVIEW + human accept): {review_waste} ({pct(review_waste, reviewed):.2f}% of reviewed)")
    print(f"misses(auto PASS + human reject): {misses} ({pct(misses, reviewed):.2f}% of reviewed)")
    print(f"overblocked(auto FAIL + human accept): {overblocked} ({pct(overblocked, reviewed):.2f}% of reviewed)")

    print("\nVerdicts:", dict(verdict_counts))
    print("Severities:", dict(severity_counts))
    print("Top categories:", category_counts.most_common(10))

    if reviewed:
        print("\n--- Automation vs human confusion (reviewed set) ---")
        for key, count in confusion_counts.most_common():
            auto, human = key.split("__", 1)
            print(f"{auto:16s} {human:14s} count={count:4d} ({pct(count, reviewed):6.2f}%)")

    print("\n--- Flag rejection precision (reviewed set) ---")
    for flg, count, rr in top_k_rate(flag_rates, k=12):
        print(f"{flg:24s} count={count:3d} reject_rate={rr}")

    print("\n--- Decision-reason rejection precision (reviewed set) ---")
    for rsn, count, rr in top_k_rate(reason_rates, k=12):
        print(f"{rsn:28s} count={count:3d} reject_rate={rr}")

    print("\n--- Top flags by task_type (all samples) ---")
    for task_type in sorted(flags_by_task):
        print(f"{task_type:24s} {flags_by_task[task_type].most_common(5)}")

    if flags_by_policy_section:
        print("\n--- Top policy QA flags by policy section (all samples) ---")
        for section in sorted(flags_by_policy_section):
            print(f"{section:32s} {flags_by_policy_section[section].most_common(5)}")

    if "UNKNOWN_OUTCOME" not in outcome_counts or len(outcome_counts) > 1:
        print("\n--- Top flags by injected_outcome (all samples) ---")
        for outcome in sorted(flags_by_outcome):
            print(f"{outcome:24s} {flags_by_outcome[outcome].most_common(5)}")

    print(f"\nInputs: {evals_path} + {reviews_path}\n")
    write_machine_readable_reports(report_summary, json_out=json_out, csv_out=csv_out)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate a policy deployment-readiness report.")
    parser.add_argument("run_dir")
    parser.add_argument("--json-out")
    parser.add_argument("--csv-out")
    args = parser.parse_args()
    main(args.run_dir, json_out=args.json_out, csv_out=args.csv_out)
