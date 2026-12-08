select
    year_month,
    product,
    timely_response_rate,
    monetary_relief_rate,
    non_monetary_relief_rate
from {{ ref('mart_payments_sla_monthly') }}
where
    timely_response_rate < 0.0
    or timely_response_rate > 1.0
    or monetary_relief_rate < 0.0
    or monetary_relief_rate > 1.0
    or non_monetary_relief_rate < 0.0
    or non_monetary_relief_rate > 1.0
