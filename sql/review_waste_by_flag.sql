-- Flags that contribute most to expected-PASS items routed to human review.
select
  f.run_id,
  flag.value as flag,
  count(*) as flagged_samples,
  sum(f.is_review_waste) as review_waste,
  avg(f.is_review_waste) as review_waste_rate,
  avg(case when f.gold_review_label in ('INCORRECT', 'UNUSABLE') then 1.0 else 0.0 end) as incorrect_unusable_rate
from fact_evaluations f,
     json_each(f.flags_json) as flag
group by f.run_id, flag.value
order by review_waste desc, flagged_samples desc;
