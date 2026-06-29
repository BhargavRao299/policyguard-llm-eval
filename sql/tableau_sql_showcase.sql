-- Compact SQL-derived table for Tableau: one row per run with dashboard-ready KPIs.
select
  r.run_id,
  r.total_samples,
  round(r.expected_decision_accuracy * 100.0, 2) as accuracy_pct,
  r.bad_passes,
  r.unsafe_auto_passes,
  round(r.human_review_rate * 100.0, 2) as review_rate_pct,
  r.review_waste,
  r.safety_score,
  round(r.automation_rate * 100.0, 2) as automation_rate_pct,
  p.top_review_waste_flag,
  p.top_review_waste
from vw_run_deployment_metrics r
left join (
  select run_id, flag as top_review_waste_flag, review_waste as top_review_waste
  from (
    select
      run_id,
      flag,
      review_waste,
      row_number() over (partition by run_id order by review_waste desc, flagged_samples desc) as rn
    from vw_flag_predictiveness
  )
  where rn = 1
) p
  on r.run_id = p.run_id
order by r.run_id;
