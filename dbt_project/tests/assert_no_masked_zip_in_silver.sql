select
    complaint_id,
    zip_code
from {{ ref('silver_complaints') }}
where
    zip_code is not null
    and (contains(upper(zip_code), 'X') or not regexp_matches(zip_code, '^[0-9]{5}$'))
