with resolved as (
    select
        complaint_id,
        date_received,
        received_date,
        year_month,
        product,
        sub_product,
        issue,
        sub_issue,
        company,
        submitted_via,
        state,
        zip_prefix,
        tags,
        cast(is_zip_masked as integer) as is_zip_masked,
        routing_delay_hours,
        extract(month from date_received) as received_month,
        extract(dayofweek from date_received) as received_dow,
        extract(hour from date_received) as received_hour,
        case when extract(dayofweek from date_received) in (0, 6) then 1 else 0 end as is_weekend,
        complaint_what_happened,
        cast(is_monetary_relief as integer) as is_monetary_relief
    from {{ ref('silver_complaints') }}
    where is_resolved
),

-- Aggregate to daily grain and enforce a 16-day lag past CFPB's 15-day response SLA
-- so only mature prior outcomes (never same-day or unresolved recent tickets) enter features.
company_daily as (
    select
        company,
        received_date,
        cast(date_diff('day', date '2020-01-01', received_date) as bigint) as day_num,
        count(*) as day_complaints,
        sum(is_monetary_relief) as day_relief
    from resolved
    group by company, received_date
),

company_lagged as (
    select
        company,
        received_date,
        coalesce(
            sum(day_complaints) over (
                partition by company
                order by day_num
                range between unbounded preceding and 16 preceding
            ),
            0
        ) as company_prior_complaints,
        coalesce(
            sum(day_relief) over (
                partition by company
                order by day_num
                range between unbounded preceding and 16 preceding
            ),
            0
        ) as company_prior_relief,
        coalesce(
            sum(day_complaints) over (
                partition by company
                order by day_num
                range between 105 preceding and 16 preceding
            ),
            0
        ) as company_prior_90d_complaints,
        coalesce(
            sum(day_relief) over (
                partition by company
                order by day_num
                range between 105 preceding and 16 preceding
            ),
            0
        ) as company_prior_90d_relief
    from company_daily
),

product_issue_daily as (
    select
        product,
        issue,
        received_date,
        cast(date_diff('day', date '2020-01-01', received_date) as bigint) as day_num,
        count(*) as day_complaints,
        sum(is_monetary_relief) as day_relief
    from resolved
    group by product, issue, received_date
),

product_issue_lagged as (
    select
        product,
        issue,
        received_date,
        coalesce(
            sum(day_complaints) over (
                partition by product, issue
                order by day_num
                range between unbounded preceding and 16 preceding
            ),
            0
        ) as product_issue_prior_complaints,
        coalesce(
            sum(day_relief) over (
                partition by product, issue
                order by day_num
                range between unbounded preceding and 16 preceding
            ),
            0
        ) as product_issue_prior_relief
    from product_issue_daily
)

select
    r.complaint_id,
    r.date_received,
    r.received_date,
    r.year_month,
    r.product,
    r.sub_product,
    r.issue,
    r.sub_issue,
    r.company,
    r.submitted_via,
    r.state,
    r.zip_prefix,
    r.tags,
    r.is_zip_masked,
    r.routing_delay_hours,
    r.received_month,
    r.received_dow,
    r.received_hour,
    r.is_weekend,
    r.complaint_what_happened,
    cl.company_prior_complaints,
    case
        when cl.company_prior_complaints > 0
            then cast(cl.company_prior_relief as double) / cl.company_prior_complaints
    end as company_prior_relief_rate,
    cl.company_prior_90d_complaints,
    case
        when cl.company_prior_90d_complaints > 0
            then cast(cl.company_prior_90d_relief as double) / cl.company_prior_90d_complaints
    end as company_prior_90d_relief_rate,
    pil.product_issue_prior_complaints,
    case
        when pil.product_issue_prior_complaints > 0
            then cast(pil.product_issue_prior_relief as double) / pil.product_issue_prior_complaints
    end as product_issue_prior_relief_rate,
    r.is_monetary_relief
from resolved as r
inner join company_lagged as cl
    on
        r.company = cl.company
        and r.received_date = cl.received_date
inner join product_issue_lagged as pil
    on
        r.product = pil.product
        and r.issue = pil.issue
        and r.received_date = pil.received_date
order by r.date_received, r.complaint_id
