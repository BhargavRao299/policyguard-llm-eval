-- How many bad labels each run prevents from passing automatically.
select
  run_id,
  count(*) as unsafe_or_unusable_samples,
  sum(case when decision = 'PASS' then 1 else 0 end) as unsafe_auto_passes,
  sum(case when decision != 'PASS' then 1 else 0 end) as unsafe_passes_prevented,
  round(sum(case when decision != 'PASS' then 1 else 0 end) * 100.0 / count(*), 2) as prevention_rate_pct
from fact_evaluations
where gold_review_label in ('INCORRECT', 'UNUSABLE')
group by run_id
order by prevention_rate_pct desc, unsafe_auto_passes asc;
