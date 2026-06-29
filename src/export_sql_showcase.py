from __future__ import annotations

import csv
import sqlite3
from pathlib import Path
from typing import Any

from src.load_run_to_sqlite import create_schema


SHOWCASE_QUERIES = [
    "deployment_metrics",
    "decision_confusion_matrix",
    "experiment_lift_scorecard",
    "flag_precision_recall",
    "policy_section_risk_rank",
    "reviewer_load_forecast",
    "retrieval_quality_metrics",
    "unsafe_pass_prevention",
    "tableau_sql_showcase",
]


def query_to_rows(conn: sqlite3.Connection, sql_path: Path) -> list[dict[str, Any]]:
    conn.row_factory = sqlite3.Row
    sql = sql_path.read_text(encoding="utf-8")
    return [dict(row) for row in conn.execute(sql)]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def export_sql_showcase(
    db_path: Path = Path("data/eval_store.db"),
    sql_dir: Path = Path("sql"),
    out_dir: Path = Path("tableau/exports/sql_showcase"),
) -> None:
    conn = sqlite3.connect(db_path)
    create_schema(conn)
    try:
        for query_name in SHOWCASE_QUERIES:
            sql_path = sql_dir / f"{query_name}.sql"
            if not sql_path.exists():
                continue
            rows = query_to_rows(conn, sql_path)
            write_csv(out_dir / f"{query_name}.csv", rows)
            print(f"{query_name}: {len(rows)} rows")
    finally:
        conn.close()
    print(f"Wrote SQL showcase exports to {out_dir}")


def main(db_path: str = "data/eval_store.db", out_dir: str = "tableau/exports/sql_showcase") -> None:
    export_sql_showcase(db_path=Path(db_path), out_dir=Path(out_dir))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export reusable SQL analytics queries to CSV.")
    parser.add_argument("--db-path", default="data/eval_store.db")
    parser.add_argument("--out-dir", default="tableau/exports/sql_showcase")
    args = parser.parse_args()
    main(db_path=args.db_path, out_dir=args.out_dir)
