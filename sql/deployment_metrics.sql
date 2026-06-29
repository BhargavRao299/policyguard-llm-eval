-- Deployment-readiness metrics by run.
select
  run_id,
  count(*) as total_samples,
  avg(is_expected_match) as expected_decision_accuracy,
  avg(case when decision != 'NEEDS_REVIEW' then 1.0 else 0.0 end) as automation_rate,
  avg(case when decision = 'NEEDS_REVIEW' then 1.0 else 0.0 end) as human_review_rate,
  sum(is_bad_pass) as bad_passes,
  avg(is_bad_pass) as bad_pass_rate,
  sum(is_overblock) as overblocks,
  sum(is_review_waste) as review_waste
from fact_evaluations
group by run_id
order by run_id;
