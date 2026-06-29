-- Actual decision vs expected decision confusion matrix.
select
  run_id,
  expected_decision,
  decision as actual_decision,
  count(*) as sample_count,
  round(count(*) * 100.0 / sum(count(*)) over (partition by run_id, expected_decision), 2) as pct_within_expected_decision
from fact_evaluations
group by run_id, expected_decision, decision
order by run_id, expected_decision, actual_decision;
