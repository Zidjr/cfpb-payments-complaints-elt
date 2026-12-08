with distinct_dates as (
    select distinct received_date as date_day
    from {{ ref('silver_complaints') }}
    where received_date is not null
)

select
    date_day,
    strftime(date_day, '%Y-%m') as year_month,
    extract(year from date_day) as year_num,
    extract(month from date_day) as month_num,
    extract(dayofweek from date_day) as day_of_week,
    extract(dayofweek from date_day) in (0, 6) as is_weekend
from distinct_dates
order by date_day
