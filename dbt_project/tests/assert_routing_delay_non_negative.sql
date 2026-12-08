select
    complaint_id,
    routing_delay_hours
from {{ ref('silver_complaints') }}
where routing_delay_hours < 0
