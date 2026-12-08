with raw_source as (
    select
        cast(complaint_id as varchar) as complaint_id,
        cast(date_received as varchar) as date_received_raw,
        cast(date_sent_to_company as varchar) as date_sent_to_company_raw,
        cast(product as varchar) as product,
        cast(sub_product as varchar) as sub_product,
        cast(issue as varchar) as issue,
        cast(sub_issue as varchar) as sub_issue,
        cast(company as varchar) as company,
        cast(company_public_response as varchar) as company_public_response,
        cast(company_response as varchar) as company_response,
        cast(timely as varchar) as timely,
        cast(submitted_via as varchar) as submitted_via,
        cast(state as varchar) as state,
        cast(zip_code as varchar) as zip_code_raw,
        cast(tags as varchar) as tags,
        cast(complaint_what_happened as varchar) as complaint_what_happened,
        filename as _ingested_file
    from read_json(
        '{{ var("raw_data_glob") }}',
        format = 'newline_delimited',
        filename = true,
        hive_partitioning = false,
        union_by_name = true,
        columns = {
            'complaint_id': 'VARCHAR',
            'date_received': 'VARCHAR',
            'date_sent_to_company': 'VARCHAR',
            'product': 'VARCHAR',
            'sub_product': 'VARCHAR',
            'issue': 'VARCHAR',
            'sub_issue': 'VARCHAR',
            'company': 'VARCHAR',
            'company_public_response': 'VARCHAR',
            'company_response': 'VARCHAR',
            'timely': 'VARCHAR',
            'submitted_via': 'VARCHAR',
            'state': 'VARCHAR',
            'zip_code': 'VARCHAR',
            'tags': 'VARCHAR',
            'complaint_what_happened': 'VARCHAR'
        }
    )
)

select * from raw_source
