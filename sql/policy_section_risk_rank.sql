-- Rank policy sections by failure and review-waste concentration.
select
  run_id,
  policy_section,
  risk_level,
  total_samples,
  round(expected_decision_accuracy * 100.0, 2) as accuracy_pct,
  round((1.0 - expected_decision_accuracy) * 100.0, 2) as failure_rate_pct,
  round(review_rate * 100.0, 2) as review_rate_pct,
  review_waste,
  round(review_waste_rate * 100.0, 2) as review_waste_rate_pct,
  dense_rank() over (
    partition by run_id
    order by review_waste desc, (1.0 - expected_decision_accuracy) desc
  ) as section_risk_rank
from vw_policy_section_risk_matrix
order by run_id, section_risk_rank, policy_section, risk_level;
