from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def is_dashboard_compatible(run_dir: Path) -> bool:
    rows = read_jsonl(run_dir / "evals.jsonl")
    return bool(rows) and {"decision", "expected_decision"}.issubset(rows[0].keys())


def available_runs() -> list[Path]:
    runs_dir = Path("data/runs")
    if not runs_dir.exists():
        return []
    return sorted([path for path in runs_dir.iterdir() if is_dashboard_compatible(path)])


def main() -> None:
    try:
        import pandas as pd
        import streamlit as st
    except Exception as exc:
        print("Streamlit dashboard requires streamlit and pandas.")
        print(f"Import error: {type(exc).__name__}: {exc}")
        return

    st.set_page_config(page_title="Policy QA Evaluation Dashboard", layout="wide")
    st.title("Policy QA Evaluation Dashboard")

    runs = available_runs()
    if not runs:
        st.warning("No evaluated runs found under data/runs.")
        return

    selected = st.sidebar.selectbox("Run", runs, format_func=lambda path: path.name)
    evals = read_jsonl(selected / "evals.jsonl")
    df = pd.DataFrame(evals)
    if df.empty:
        st.warning("Selected run has no eval records.")
        return
    required_columns = {"decision", "expected_decision"}
    missing_required = sorted(required_columns - set(df.columns))
    if missing_required:
        st.error(f"Selected run is not dashboard-compatible. Missing columns: {', '.join(missing_required)}")
        st.caption(f"Run: {selected}")
        return

    if "flags" not in df:
        df["flags"] = [[] for _ in range(len(df))]
    df["flags"] = df["flags"].apply(lambda value: value if isinstance(value, list) else [])
    if "risk_level" not in df:
        df["risk_level"] = "UNKNOWN"
    if "retrieval_quality" not in df:
        df["retrieval_quality"] = "UNKNOWN"

    df["is_expected_match"] = df["decision"].eq(df["expected_decision"])
    df["is_bad_pass"] = df["decision"].eq("PASS") & df["expected_decision"].ne("PASS")
    df["is_review_waste"] = df["decision"].eq("NEEDS_REVIEW") & df["expected_decision"].eq("PASS")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Samples", len(df))
    c2.metric("Accuracy", f"{df['is_expected_match'].mean() * 100:.2f}%")
    c3.metric("Review Rate", f"{df['decision'].eq('NEEDS_REVIEW').mean() * 100:.2f}%")
    c4.metric("Bad Passes", int(df["is_bad_pass"].sum()))

    left, right = st.columns(2)
    with left:
        st.subheader("Decision Distribution")
        st.bar_chart(df["decision"].value_counts())
    with right:
        st.subheader("Risk Level vs Accuracy")
        st.bar_chart(df.groupby("risk_level", dropna=False)["is_expected_match"].mean())

    st.subheader("Review Waste by Flag")
    flags = df[["sample_id", "flags", "is_review_waste"]].explode("flags").dropna(subset=["flags"])
    if not flags.empty:
        st.bar_chart(flags.groupby("flags")["is_review_waste"].sum().sort_values(ascending=False).head(15))
    else:
        st.info("No flags found for this run.")

    st.subheader("Retrieval Quality Breakdown")
    st.dataframe(
        df.groupby("retrieval_quality", dropna=False).agg(
            total=("sample_id", "count"),
            accuracy=("is_expected_match", "mean"),
            review_rate=("decision", lambda s: (s == "NEEDS_REVIEW").mean()),
        )
    )

    st.subheader("Prompt Comparison")
    prompt_reports = sorted(Path("data/runs").glob("*/reports/prompt_comparison.json"))
    if prompt_reports:
        report_path = st.selectbox("Prompt comparison report", prompt_reports, format_func=lambda path: path.parent.parent.name)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        rows = [
            {"metric": metric, "run_a": values["a"], "run_b": values["b"]}
            for metric, values in report.get("metrics", {}).items()
        ]
        st.dataframe(pd.DataFrame(rows))
    else:
        st.info("No prompt comparison report found.")


if __name__ == "__main__":
    main()
