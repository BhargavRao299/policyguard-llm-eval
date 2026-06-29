-- Flag predictiveness with precision, recall, review waste, and prevention counts.
with bad_totals as (
  select
    run_id,
    sum(case when gold_review_label in ('INCORRECT', 'UNUSABLE') then 1 else 0 end) as bad_total
  from fact_evaluations
  group by run_id
)
select
  f.run_id,
  f.flag,
  f.flagged_samples,
  round(f.incorrect_unusable_precision * 100.0, 2) as precision_for_bad_labels_pct,
  round((f.incorrect_unusable_count * 100.0) / nullif(b.bad_total, 0), 2) as recall_for_bad_labels_pct,
  f.review_waste,
  f.bad_pass_prevention_count,
  case
    when f.flag in ('UNSAFE_PERMISSION_GRANTED', 'CONTRADICTS_POLICY')
         and f.incorrect_unusable_precision >= 0.9 then 'keep auto-fail'
    when f.review_waste >= 10 and f.incorrect_unusable_precision < 0.4 then 'soften or risk-gate'
    when f.bad_pass_prevention_count > 0 and f.incorrect_unusable_precision >= 0.6 then 'keep strong routing'
    else 'monitor'
  end as recommendation
from vw_flag_predictiveness f
join bad_totals b
  on f.run_id = b.run_id
order by f.run_id, f.review_waste desc, f.incorrect_unusable_precision desc;
