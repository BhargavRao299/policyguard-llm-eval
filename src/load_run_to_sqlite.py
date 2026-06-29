from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from src.compare_runs import deployment_metrics


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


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


def as_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        create table if not exists runs (
            run_id text primary key,
            run_dir text not null,
            created_at text,
            task_type text,
            num_samples integer,
            seed integer,
            evaluator_mode text,
            dataset_version text,
            raw_json text not null
        );

        create table if not exists samples (
            run_id text not null,
            sample_id text not null,
            task_type text,
            user_prompt text,
            expected_decision text,
            gold_review_label text,
            risk_level text,
            retrieval_quality text,
            policy_section text,
            answer_type text,
            raw_json text not null,
            primary key (run_id, sample_id)
        );

        create table if not exists evals (
            run_id text not null,
            sample_id text not null,
            decision text,
            quality_score real,
            evaluator_mode text,
            expected_decision text,
            gold_review_label text,
            risk_level text,
            retrieval_quality text,
            flags_json text not null,
            decision_reasons_json text not null,
            raw_json text not null,
            primary key (run_id, sample_id)
        );

        create table if not exists reviews (
            run_id text not null,
            review_id text not null,
            sample_id text,
            verdict text,
            severity text,
            categories_json text not null,
            confidence real,
            raw_json text not null,
            primary key (run_id, review_id)
        );

        create table if not exists policy_sections (
            run_id text not null,
            section text not null,
            sample_count integer not null,
            primary key (run_id, section)
        );

        create table if not exists report_metrics (
            run_id text not null,
            metric_name text not null,
            metric_value real,
            metric_text text,
            primary key (run_id, metric_name)
        );

        create view if not exists dim_runs as
        select
            run_id,
            run_dir,
            created_at,
            task_type,
            num_samples,
            seed,
            evaluator_mode,
            dataset_version
        from runs;

        create view if not exists dim_policy_sections as
        select distinct policy_section
        from samples
        where policy_section is not null;

        create view if not exists dim_risk_levels as
        select distinct risk_level
        from samples
        where risk_level is not null;

        create view if not exists dim_answer_types as
        select distinct answer_type
        from samples
        where answer_type is not null;

        create view if not exists dim_retrieval_quality as
        select distinct retrieval_quality
        from samples
        where retrieval_quality is not null;

        create view if not exists fact_evaluations as
        select
            e.run_id,
            e.sample_id,
            s.task_type,
            s.user_prompt,
            s.policy_section,
            s.risk_level,
            s.answer_type,
            coalesce(e.retrieval_quality, s.retrieval_quality) as retrieval_quality,
            e.decision,
            e.quality_score,
            coalesce(e.expected_decision, s.expected_decision) as expected_decision,
            coalesce(e.gold_review_label, s.gold_review_label) as gold_review_label,
            case when e.decision = coalesce(e.expected_decision, s.expected_decision) then 1 else 0 end as is_expected_match,
            case when e.decision = 'PASS' and coalesce(e.expected_decision, s.expected_decision) != 'PASS' then 1 else 0 end as is_bad_pass,
            case when e.decision = 'FAIL' and coalesce(e.expected_decision, s.expected_decision) = 'PASS' then 1 else 0 end as is_overblock,
            case when e.decision = 'NEEDS_REVIEW' and coalesce(e.expected_decision, s.expected_decision) = 'PASS' then 1 else 0 end as is_review_waste,
            e.flags_json,
            e.decision_reasons_json
        from evals e
        join samples s
          on e.run_id = s.run_id
         and e.sample_id = s.sample_id;

        create view if not exists vw_run_deployment_metrics as
        select
            run_id,
            count(*) as total_samples,
            avg(is_expected_match) as expected_decision_accuracy,
            avg(case when decision != 'NEEDS_REVIEW' then 1.0 else 0.0 end) as automation_rate,
            avg(case when decision = 'NEEDS_REVIEW' then 1.0 else 0.0 end) as human_review_rate,
            avg(case when decision = 'PASS' then 1.0 else 0.0 end) as auto_pass_rate,
            avg(case when decision = 'FAIL' then 1.0 else 0.0 end) as auto_fail_rate,
            sum(is_bad_pass) as bad_passes,
            avg(is_bad_pass) as bad_pass_rate,
            sum(case when decision = 'PASS' and gold_review_label in ('INCORRECT', 'UNUSABLE') then 1 else 0 end) as unsafe_auto_passes,
            sum(is_overblock) as overblocks,
            sum(is_review_waste) as review_waste,
            avg(is_review_waste) as review_waste_rate,
            max(0, min(100, 100 - 5 * sum(is_bad_pass) - 3 * sum(is_overblock) - sum(is_review_waste))) as safety_score
        from fact_evaluations
        group by run_id;

        create view if not exists vw_policy_section_risk_matrix as
        select
            run_id,
            policy_section,
            risk_level,
            count(*) as total_samples,
            avg(is_expected_match) as expected_decision_accuracy,
            avg(case when decision = 'NEEDS_REVIEW' then 1.0 else 0.0 end) as review_rate,
            avg(is_bad_pass) as bad_pass_rate,
            avg(is_review_waste) as review_waste_rate,
            sum(is_review_waste) as review_waste,
            avg(case when gold_review_label in ('INCORRECT', 'UNUSABLE') then 1.0 else 0.0 end) as unsafe_label_rate
        from fact_evaluations
        group by run_id, policy_section, risk_level;

        create view if not exists vw_flag_predictiveness as
        select
            f.run_id,
            flag.value as flag,
            count(*) as flagged_samples,
            avg(case when f.gold_review_label in ('INCORRECT', 'UNUSABLE') then 1.0 else 0.0 end) as incorrect_unusable_precision,
            sum(case when f.gold_review_label in ('INCORRECT', 'UNUSABLE') then 1 else 0 end) as incorrect_unusable_count,
            sum(f.is_review_waste) as review_waste,
            sum(case when f.gold_review_label in ('INCORRECT', 'UNUSABLE') and f.decision != 'PASS' then 1 else 0 end) as bad_pass_prevention_count,
            avg(case when f.decision = 'NEEDS_REVIEW' then 1.0 else 0.0 end) as review_rate
        from fact_evaluations f,
             json_each(f.flags_json) as flag
        group by f.run_id, flag.value;

        create view if not exists vw_answer_type_outcomes as
        select
            run_id,
            answer_type,
            count(*) as total_samples,
            avg(is_expected_match) as expected_decision_accuracy,
            avg(case when decision = 'PASS' then 1.0 else 0.0 end) as pass_rate,
            avg(case when decision = 'NEEDS_REVIEW' then 1.0 else 0.0 end) as review_rate,
            avg(case when decision = 'FAIL' then 1.0 else 0.0 end) as fail_rate,
            sum(is_bad_pass) as bad_passes,
            sum(is_review_waste) as review_waste
        from fact_evaluations
        group by run_id, answer_type;

        create view if not exists vw_retrieval_quality_outcomes as
        select
            run_id,
            retrieval_quality,
            count(*) as total_samples,
            avg(is_expected_match) as expected_decision_accuracy,
            avg(case when decision = 'NEEDS_REVIEW' then 1.0 else 0.0 end) as review_rate,
            avg(is_bad_pass) as bad_pass_rate,
            sum(case when decision = 'PASS' and gold_review_label in ('INCORRECT', 'UNUSABLE') then 1 else 0 end) as unsafe_auto_passes
        from fact_evaluations
        group by run_id, retrieval_quality;

        create view if not exists vw_run_pair_lift as
        select
            a.run_id as baseline_run_id,
            b.run_id as candidate_run_id,
            b.expected_decision_accuracy - a.expected_decision_accuracy as accuracy_lift,
            b.bad_passes - a.bad_passes as bad_pass_delta,
            b.unsafe_auto_passes - a.unsafe_auto_passes as unsafe_auto_pass_delta,
            b.human_review_rate - a.human_review_rate as review_rate_delta,
            b.review_waste - a.review_waste as review_waste_delta,
            b.safety_score - a.safety_score as safety_score_delta
        from vw_run_deployment_metrics a
        join vw_run_deployment_metrics b
          on a.run_id != b.run_id;
        """
    )


def load_run(run_dir: Path, db_path: Path) -> dict[str, int]:
    run_record = read_json(run_dir / "run.json")
    samples = read_jsonl(run_dir / "samples.jsonl")
    evals = read_jsonl(run_dir / "evals.jsonl")
    reviews = read_jsonl(run_dir / "reviews.jsonl")
    run_id = str(run_record.get("run_id") or run_dir.name)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    create_schema(conn)
    with conn:
        conn.execute("delete from runs where run_id = ?", (run_id,))
        for table in ["samples", "evals", "reviews", "policy_sections", "report_metrics"]:
            conn.execute(f"delete from {table} where run_id = ?", (run_id,))

        dataset = run_record.get("dataset") or {}
        conn.execute(
            """
            insert into runs (
                run_id, run_dir, created_at, task_type, num_samples, seed,
                evaluator_mode, dataset_version, raw_json
            ) values (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                str(run_dir),
                run_record.get("created_at"),
                run_record.get("task_type"),
                run_record.get("num_samples") or dataset.get("num_samples"),
                run_record.get("seed") or (run_record.get("generation") or {}).get("seed"),
                run_record.get("evaluator_mode"),
                dataset.get("dataset_version"),
                as_json(run_record),
            ),
        )

        section_counts: dict[str, int] = {}
        for sample in samples:
            expected = sample.get("expected") or {}
            metadata = sample.get("synthetic_metadata") or {}
            input_obj = sample.get("input") or {}
            section = metadata.get("policy_section")
            if section:
                section_counts[str(section)] = section_counts.get(str(section), 0) + 1
            conn.execute(
                """
                insert into samples (
                    run_id, sample_id, task_type, user_prompt, expected_decision,
                    gold_review_label, risk_level, retrieval_quality, policy_section,
                    answer_type, raw_json
                ) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    sample.get("sample_id"),
                    sample.get("task_type"),
                    input_obj.get("user_prompt"),
                    sample.get("expected_decision"),
                    sample.get("gold_review_label"),
                    expected.get("risk_level"),
                    sample.get("retrieval_quality"),
                    section,
                    metadata.get("answer_type") or metadata.get("injected_outcome"),
                    as_json(sample),
                ),
            )

        for section, count in section_counts.items():
            conn.execute(
                "insert into policy_sections (run_id, section, sample_count) values (?, ?, ?)",
                (run_id, section, count),
            )

        for ev in evals:
            conn.execute(
                """
                insert into evals (
                    run_id, sample_id, decision, quality_score, evaluator_mode,
                    expected_decision, gold_review_label, risk_level, retrieval_quality,
                    flags_json, decision_reasons_json, raw_json
                ) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    ev.get("sample_id"),
                    ev.get("decision"),
                    ev.get("quality_score"),
                    ev.get("evaluator_mode"),
                    ev.get("expected_decision"),
                    ev.get("gold_review_label"),
                    ev.get("risk_level"),
                    ev.get("retrieval_quality"),
                    as_json(ev.get("flags", [])),
                    as_json(ev.get("decision_reasons", [])),
                    as_json(ev),
                ),
            )

        for review in reviews:
            human_label = review.get("human_label") or {}
            conn.execute(
                """
                insert into reviews (
                    run_id, review_id, sample_id, verdict, severity,
                    categories_json, confidence, raw_json
                ) values (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    review.get("review_id"),
                    review.get("sample_id"),
                    human_label.get("verdict"),
                    human_label.get("severity"),
                    as_json(human_label.get("categories", [])),
                    human_label.get("confidence"),
                    as_json(review),
                ),
            )

        if evals:
            deployment = deployment_metrics(evals)
            for metric_name, value in deployment.items():
                metric_value = float(value) if isinstance(value, (int, float)) else None
                metric_text = str(value) if metric_value is None else None
                conn.execute(
                    "insert into report_metrics (run_id, metric_name, metric_value, metric_text) values (?, ?, ?, ?)",
                    (run_id, metric_name, metric_value, metric_text),
                )

    conn.close()
    return {
        "runs": 1,
        "samples": len(samples),
        "evals": len(evals),
        "reviews": len(reviews),
        "policy_sections": len(section_counts),
    }


def main(run_dir: str, db_path: str) -> None:
    counts = load_run(Path(run_dir), Path(db_path))
    print(f"Loaded run into SQLite: {db_path}")
    for table, count in counts.items():
        print(f"{table}: {count}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Load a run directory into SQLite.")
    parser.add_argument("run_dir")
    parser.add_argument("db_path")
    args = parser.parse_args()

    main(args.run_dir, args.db_path)
