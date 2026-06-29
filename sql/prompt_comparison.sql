-- Compare prompt/model variants loaded into SQLite.
select
  run_id,
  count(*) as total_samples,
  avg(is_expected_match) as expected_decision_accuracy,
  avg(case when decision = 'NEEDS_REVIEW' then 1.0 else 0.0 end) as review_rate,
  sum(is_bad_pass) as bad_passes,
  sum(is_review_waste) as review_waste,
  avg(quality_score) as avg_quality_score
from fact_evaluations
where run_id like '%prompt%'
group by run_id
order by run_id;
