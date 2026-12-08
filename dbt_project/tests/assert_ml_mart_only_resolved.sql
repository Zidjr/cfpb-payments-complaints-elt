select m.complaint_id
from {{ ref('mart_ml_complaint_features') }} as m
inner join {{ ref('silver_complaints') }} as s
    on m.complaint_id = s.complaint_id
where not s.is_resolved
