# Tableau Dashboard Guide

Connect Tableau to the CSV files in `tableau/exports/`. These exports are produced by:

```bash
python -m src.export_tableau_data \
  --db-path data/eval_store.db \
  --out-dir tableau/exports
```

## Exported Tables

- `fact_evaluations.csv`: one row per evaluated sample, with decision, expected decision, risk level, policy section, answer type, retrieval quality, flags JSON, and correctness indicators.
- `run_metrics.csv`: one row per run with deployment-readiness KPIs.
- `flag_metrics.csv`: flag-level counts, rejection precision, review waste, and bad-pass prevention counts.
- `retrieval_metrics.csv`: retrieval method and retrieval quality breakdowns.
- `prompt_metrics.csv`: baseline/policy-aware and prompt v1/v2 metric comparisons.
- `drift_metrics.csv`: drift deltas and alert text between selected runs.

## SQL Showcase Exports

For stronger SQL/Data Engineering evidence, export query-derived tables:

```bash
python -m src.export_sql_showcase \
  --db-path data/eval_store.db \
  --out-dir tableau/exports/sql_showcase
```

These files are generated from reusable SQL in `sql/`:

- `sql_showcase/deployment_metrics.csv`
- `sql_showcase/decision_confusion_matrix.csv`
- `sql_showcase/experiment_lift_scorecard.csv`
- `sql_showcase/flag_precision_recall.csv`
- `sql_showcase/policy_section_risk_rank.csv`
- `sql_showcase/reviewer_load_forecast.csv`
- `sql_showcase/retrieval_quality_metrics.csv`
- `sql_showcase/unsafe_pass_prevention.csv`
- `sql_showcase/tableau_sql_showcase.csv`

Use these when you want Tableau pages to visibly come from SQL analytics rather than direct CSV summaries.

## Page 1: Executive Deployment Readiness

Purpose: make the deployment result obvious to a non-technical stakeholder.

Primary table:

- `run_metrics.csv`
- optional SQL version: `sql_showcase/tableau_sql_showcase.csv`

Recommended filters:

- `run_label`
- `experiment_family`

KPI cards:

- `expected_decision_accuracy_pct`
- `bad_passes`
- `unsafe_auto_passes`
- `human_review_rate_pct`
- `review_waste`
- `safety_score`
- `automation_rate_pct`

Charts:

- Decision distribution bar chart:
  - columns: `run_label`
  - measures: `pass_count`, `needs_review_count`, `fail_count`
- Baseline vs policy-aware comparison table:
  - use `prompt_metrics.csv`
  - filter `comparison_type = baseline_vs_policy_aware`
- Safety score by run:
  - columns: `run_label`
  - rows: `safety_score`

Main insight:

Policy-aware evaluation eliminated unsafe auto-passes while keeping review routing explainable.

## Page 2: Baseline vs Policy-Aware Comparison

Purpose: show the experimental improvement from generic evaluation to policy-aware evaluation.

Primary tables:

- `run_metrics.csv`
- `prompt_metrics.csv`
- optional SQL version: `sql_showcase/experiment_lift_scorecard.csv`

Recommended runs:

- `Baseline`
- `Policy-Aware`
- `Retrieval-Aware Token Overlap`
- `Prompt v2`

Metrics:

- `expected_decision_accuracy_pct`
- `bad_passes`
- `unsafe_auto_passes`
- `human_review_rate_pct`
- `review_waste`
- `safety_score`

Charts:

- Side-by-side bars by `run_label` for accuracy, review rate, and safety score.
- Metric comparison table from `prompt_metrics.csv`.
- Improvement labels using `value_b - value_a`.

Example headline:

Policy-aware routing improved expected-decision accuracy from 47.5% to 87.0% and reduced unsafe auto-passes from 14 to 0.

## Page 3: Risk and Policy Section Analysis

Purpose: identify policy areas and answer types that create evaluation risk.

Primary tables:

- `fact_evaluations.csv`
- `flag_metrics.csv`
- optional SQL version: `sql_showcase/policy_section_risk_rank.csv`

Visuals:

- Heatmap: `policy_section` by `decision`, count of `sample_id`.
- Bar chart: review rate by `risk_level`.
  - calculated field: average of `decision = "NEEDS_REVIEW"`.
- Bar chart: unsafe or high-precision flags by `policy_section`.
  - use `flag_metrics.csv`
  - fields: `policy_section`, `flag`, `flag_count`.
- Table: highest review-waste sections.
  - use `fact_evaluations.csv`
  - group by `policy_section`
  - sum `is_review_waste`.

Useful calculated fields:

```text
Review Rate = AVG(IIF([decision] = "NEEDS_REVIEW", 1, 0))
Failure Rate = 1 - AVG([is_expected_match])
Bad Pass Rate = AVG([is_bad_pass])
```

## Page 4: Human Review Efficiency

Purpose: answer whether humans are reviewing the right items.

Primary tables:

- `fact_evaluations.csv`
- `flag_metrics.csv`
- `run_metrics.csv`
- optional SQL versions: `sql_showcase/decision_confusion_matrix.csv`, `sql_showcase/reviewer_load_forecast.csv`

KPIs:

- `needs_review_count`
- `correct_review_routing`
- `review_waste`
- `review_waste_rate_pct`

Visuals:

- Stacked bar: actual `decision` by `expected_decision`.
- Review waste by flag:
  - use `flag_metrics.csv`
  - bars: `review_waste` by `flag`.
- Review waste by risk level:
  - use `fact_evaluations.csv`
  - sum `is_review_waste` by `risk_level`.
- Flag tuning table:
  - `flag`
  - `incorrect_unusable_precision_pct`
  - `incorrect_unusable_recall_pct`
  - `review_waste`
  - `bad_pass_prevention_count`

Main question:

Are review queues capturing ambiguous or risky answers without wasting too much reviewer time on expected-pass answers?

## Page 5: Retrieval and Prompt Quality

Purpose: show RAG quality and prompt/model improvement.

Primary tables:

- `retrieval_metrics.csv`
- `prompt_metrics.csv`
- `run_metrics.csv`
- optional SQL versions: `sql_showcase/retrieval_quality_metrics.csv`, `sql_showcase/unsafe_pass_prevention.csv`

Visuals:

- Retrieval quality breakdown:
  - `retrieval_quality`
  - `sample_count`
- Accuracy by retrieval method:
  - `retrieval_method`
  - `accuracy_pct`
- Wrong-section rate by run:
  - `run_label`
  - `wrong_section_rate_pct`
- Prompt v1 vs prompt v2 KPI comparison:
  - use `prompt_metrics.csv`
  - filter `comparison_type = prompt_v1_vs_v2`
- Review-rate reduction chart:
  - metric `human_review_rate_pct`
  - compare `value_a` and `value_b`.

Example headline:

Prompt v2 reduced human review rate from 49.5% to 23.5% while keeping bad passes at 0.

## Suggested Tableau Calculated Fields

```text
Accuracy = AVG([is_expected_match])
Bad Pass Rate = AVG([is_bad_pass])
Overblock Rate = AVG([is_overblock])
Review Waste Rate = AVG([is_review_waste])
Human Review Flag = IIF([decision] = "NEEDS_REVIEW", 1, 0)
Human Review Rate = AVG([Human Review Flag])
Unsafe Label Flag = IIF([gold_review_label] = "INCORRECT" OR [gold_review_label] = "UNUSABLE", 1, 0)
```

## Recommended Dashboard Story

1. Policy-aware evaluation dramatically improves deployment safety over generic evaluation.
2. The safety gain comes with a measurable human-review tradeoff.
3. Review waste is concentrated in specific flags and policy sections.
4. Retrieval and prompt quality both affect downstream deployment readiness.
5. The evaluation pipeline produces analytics-ready data that can be monitored over time.

## Strong SQL Talking Points

- Uses `fact_evaluations` and dimension views to model evaluation data in a star-schema style.
- Uses `json_each(flags_json)` to flatten evaluator flags for flag-level precision, recall, and review-waste analysis.
- Uses window functions like `dense_rank()` and `row_number()` to rank risky policy sections, top candidates, and top review-waste flags.
- Produces SQL-derived scorecards for experiment lift, reviewer load forecasting, unsafe-pass prevention, and decision confusion matrices.
