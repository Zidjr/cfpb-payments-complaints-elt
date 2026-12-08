with normalized as (
    select
        *,
        nullif(trim(complaint_id), '') as complaint_id_clean
    from {{ ref('bronze_complaints') }}
),

ranked as (
    select
        *,
        row_number() over (
            partition by complaint_id_clean
            order by
                date_sent_to_company_raw desc nulls last,
                date_received_raw desc nulls last,
                _ingested_file desc
        ) as _rn
    from normalized
    where complaint_id_clean is not null
),

deduped as (
    select
        complaint_id_clean as complaint_id,
        cast(date_received_raw as timestamp) as date_received,
        cast(date_sent_to_company_raw as timestamp) as date_sent_to_company,
        nullif(trim(product), '') as product,
        coalesce(nullif(trim(sub_product), ''), 'Not specified') as sub_product,
        coalesce(nullif(trim(issue), ''), 'Not specified') as issue,
        coalesce(nullif(trim(sub_issue), ''), 'Not specified') as sub_issue,
        nullif(upper(trim(company)), '') as company,
        nullif(trim(company_public_response), '') as company_public_response,
        nullif(trim(company_response), '') as company_response,
        coalesce(nullif(trim(timely), ''), 'Unknown') as timely,
        coalesce(nullif(trim(submitted_via), ''), 'Unknown') as submitted_via,
        nullif(trim(state), '') as state,
        nullif(trim(zip_code_raw), '') as zip_clean_raw,
        coalesce(nullif(trim(tags), ''), 'None') as tags,
        nullif(trim(complaint_what_happened), '') as complaint_what_happened,
        _ingested_file
    from ranked
    where _rn = 1
),

cleaned as (
    select
        complaint_id,
        date_received,
        cast(date_received as date) as received_date,
        strftime(date_received, '%Y-%m') as year_month,
        date_sent_to_company,
        greatest(
            0,
            coalesce(
                cast(
                    floor(date_diff('second', date_received, date_sent_to_company) / 3600.0)
                    as bigint
                ),
                0
            )
        ) as routing_delay_hours,
        product,
        sub_product,
        issue,
        sub_issue,
        company,
        company_public_response,
        company_response,
        timely,
        submitted_via,
        state,
        case
            when regexp_matches(zip_clean_raw, '^[0-9]{5}$') then zip_clean_raw
        end as zip_code,
        case
            when regexp_matches(zip_clean_raw, '^[0-9]{5}$') then left(zip_clean_raw, 3)
            when regexp_matches(upper(zip_clean_raw), '^[0-9]{3}XX$') then left(zip_clean_raw, 3)
        end as zip_prefix,
        coalesce(contains(upper(zip_clean_raw), 'X'), false) as is_zip_masked,
        tags,
        complaint_what_happened,
        complaint_what_happened is not null as has_narrative,
        coalesce(timely = 'Yes', false) as is_timely,
        coalesce(company_response = 'Closed with monetary relief', false) as is_monetary_relief,
        coalesce(company_response = 'Closed with non-monetary relief', false) as is_non_monetary_relief,
        coalesce(company_response is not null and company_response != 'In progress', false) as is_resolved,
        _ingested_file
    from deduped
)

select * from cleaned
