select
    f.year_month,
    p.product,
    f.submitted_via,
    count(*) as total_complaints,
    sum(case when f.is_resolved then 1 else 0 end) as resolved_complaints,
    avg(case when f.is_timely then 1.0 else 0.0 end) as timely_response_rate,
    coalesce(
        sum(case when f.is_monetary_relief then 1.0 else 0.0 end)
        / nullif(sum(case when f.is_resolved then 1.0 else 0.0 end), 0.0),
        0.0
    ) as monetary_relief_rate,
    coalesce(
        sum(case when f.is_non_monetary_relief then 1.0 else 0.0 end)
        / nullif(sum(case when f.is_resolved then 1.0 else 0.0 end), 0.0),
        0.0
    ) as non_monetary_relief_rate,
    quantile_cont(f.routing_delay_hours, 0.5) as median_routing_delay_hours
from {{ ref('fct_complaints') }} as f
inner join {{ ref('dim_product_issue') }} as p
    on f.product_issue_key = p.product_issue_key
group by 1, 2, 3
order by 1, 2, 3
