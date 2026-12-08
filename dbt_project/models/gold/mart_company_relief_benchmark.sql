with company_stats as (
    select
        c.company,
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
    inner join {{ ref('dim_company') }} as c
        on f.company_key = c.company_key
    group by c.company
),

top_issue as (
    select
        company,
        issue as top_issue,
        row_number() over (partition by company order by issue_cnt desc, issue asc) as rn
    from (
        select
            c.company,
            p.issue,
            count(*) as issue_cnt
        from {{ ref('fct_complaints') }} as f
        inner join {{ ref('dim_company') }} as c
            on f.company_key = c.company_key
        inner join {{ ref('dim_product_issue') }} as p
            on f.product_issue_key = p.product_issue_key
        group by c.company, p.issue
    ) as grouped_issues
)

select
    cs.company,
    cs.total_complaints,
    cs.resolved_complaints,
    cs.timely_response_rate,
    cs.monetary_relief_rate,
    cs.non_monetary_relief_rate,
    cs.median_routing_delay_hours,
    ti.top_issue
from company_stats as cs
left join top_issue as ti
    on cs.company = ti.company and ti.rn = 1
order by cs.total_complaints desc, cs.company asc
