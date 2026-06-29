-- Deployment outcomes by risk level.
select
  run_id,
  risk_level,
  count(*) as total,
  avg(is_expected_match) as expected_decision_accuracy,
  avg(case when decision = 'PASS' then 1.0 else 0.0 end) as pass_rate,
  avg(case when decision = 'NEEDS_REVIEW' then 1.0 else 0.0 end) as review_rate,
  avg(case when decision = 'FAIL' then 1.0 else 0.0 end) as fail_rate,
  avg(is_bad_pass) as bad_pass_rate,
  avg(is_review_waste) as review_waste_rate
from fact_evaluations
group by run_id, risk_level
order by run_id, risk_level;
