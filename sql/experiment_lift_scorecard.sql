-- Compare every candidate run against every baseline run and rank by safety/accuracy lift.
-- Shows window functions and experiment-level SQL analytics.
with scored as (
  select
    baseline_run_id,
    candidate_run_id,
    round(accuracy_lift * 100.0, 2) as accuracy_lift_pp,
    bad_pass_delta,
    unsafe_auto_pass_delta,
    round(review_rate_delta * 100.0, 2) as review_rate_delta_pp,
    review_waste_delta,
    safety_score_delta,
    dense_rank() over (
      partition by baseline_run_id
      order by safety_score_delta desc, accuracy_lift desc, unsafe_auto_pass_delta asc
    ) as candidate_rank
  from vw_run_pair_lift
)
select *
from scored
where baseline_run_id like '%baseline%'
order by baseline_run_id, candidate_rank;
