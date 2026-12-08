with taxonomy as (
    select distinct
        product,
        sub_product,
        issue,
        sub_issue
    from {{ ref('silver_complaints') }}
)

select
    md5(product || '|' || sub_product || '|' || issue || '|' || sub_issue) as product_issue_key,
    product,
    sub_product,
    issue,
    sub_issue
from taxonomy
order by product, sub_product, issue, sub_issue
