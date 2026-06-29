-- Human review load estimates for staffing or cost conversations.
-- Assumes 4 minutes per review item by default.
with load as (
  select
    run_id,
    count(*) as total_samples,
    sum(case when decision = 'NEEDS_REVIEW' then 1 else 0 end) as review_items,
    sum(is_review_waste) as review_waste_items
  from fact_evaluations
  group by run_id
)
select
  run_id,
  total_samples,
  review_items,
  round(review_items * 100.0 / total_samples, 2) as review_rate_pct,
  review_waste_items,
  review_items * 4 as estimated_review_minutes,
  round((review_items * 4) / 60.0, 2) as estimated_review_hours,
  review_waste_items * 4 as estimated_wasted_review_minutes
from load
order by estimated_review_minutes desc;
