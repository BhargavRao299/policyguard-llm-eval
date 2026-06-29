-- Retrieval quality and downstream evaluation outcomes.
select
  run_id,
  retrieval_quality,
  count(*) as total,
  avg(is_expected_match) as expected_decision_accuracy,
  avg(case when decision = 'NEEDS_REVIEW' then 1.0 else 0.0 end) as review_rate,
  avg(is_bad_pass) as bad_pass_rate,
  avg(case when gold_review_label in ('INCORRECT', 'UNUSABLE') and decision = 'PASS' then 1.0 else 0.0 end) as unsafe_auto_pass_rate
from fact_evaluations
group by run_id, retrieval_quality
order by run_id, retrieval_quality;
