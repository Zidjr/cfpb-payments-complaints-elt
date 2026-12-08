with companies as (
    select distinct company
    from {{ ref('silver_complaints') }}
    where company is not null
)

select
    md5(company) as company_key,
    company
from companies
order by company
