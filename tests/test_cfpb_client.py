from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import httpx
import pytest
import respx

from src.ingest.backfill import (
    _iter_date_windows,
    load_watermarks,
    run_backfill_window,
    write_partitioned_jsonl,
)
from src.ingest.cfpb_client import (
    BASE_URL,
    PRODUCTS,
    CFPBClient,
    parse_export_csv_text,
)


def _make_hit(complaint_id: str, date_received: str, sort_ts: int, **overrides) -> dict:
    source = {
        "complaint_id": complaint_id,
        "date_received": date_received,
        "date_sent_to_company": date_received,
        "product": PRODUCTS["money_transfer"],
        "sub_product": "Mobile or digital wallet",
        "issue": "Fraud or scam",
        "sub_issue": None,
        "company": "Paypal Holdings, Inc",
        "company_public_response": None,
        "company_response": "Closed with explanation",
        "timely": "Yes",
        "submitted_via": "Web",
        "state": "CA",
        "zip_code": "91101",
        "tags": None,
    }
    source.update(overrides)
    return {"_id": complaint_id, "_source": source, "sort": [sort_ts, complaint_id]}


@respx.mock
def test_search_after_cursor_pagination_chains_across_pages() -> None:
    page1_payload = {
        "hits": {
            "total": {"value": 3, "relation": "eq"},
            "hits": [
                _make_hit("1001", "2025-05-02T12:00:00.000Z", 1746187200000),
                _make_hit("1002", "2025-05-02T10:00:00.000Z", 1746180000000),
            ],
        }
    }
    page2_payload = {
        "hits": {
            "total": {"value": 3, "relation": "eq"},
            "hits": [
                _make_hit("1003", "2025-05-01T08:00:00.000Z", 1746086400000),
            ],
        }
    }

    route = respx.get(BASE_URL).mock(
        side_effect=[
            httpx.Response(200, json=page1_payload),
            httpx.Response(200, json=page2_payload),
        ]
    )

    with CFPBClient(page_size=2, min_backoff_s=0.0, max_backoff_s=0.01) as client:
        records = client.fetch_window_search(
            product=PRODUCTS["money_transfer"],
            date_min=date(2025, 5, 1),
            date_max=date(2025, 5, 2),
        )

    assert [r["complaint_id"] for r in records] == ["1001", "1002", "1003"]
    assert route.call_count == 2

    first_params = dict(route.calls[0].request.url.params)
    assert first_params["no_aggs"] == "true"
    assert first_params["no_highlight"] == "true"
    assert first_params["sort"] == "created_date_desc"
    assert "search_after" not in first_params

    second_params = dict(route.calls[1].request.url.params)
    assert second_params["search_after"] == "1746180000000_1002"


@respx.mock
def test_client_retries_on_429_503_and_timeout() -> None:
    ok_payload = {
        "hits": {
            "total": {"value": 1, "relation": "eq"},
            "hits": [_make_hit("2001", "2025-05-01T12:00:00.000Z", 1746100800000)],
        }
    }
    route = respx.get(BASE_URL).mock(
        side_effect=[
            httpx.Response(429, json={"detail": "Request was throttled."}),
            httpx.Response(503, text="Service Unavailable"),
            httpx.ReadTimeout("timed out"),
            httpx.Response(200, json=ok_payload),
        ]
    )

    with CFPBClient(
        page_size=10,
        max_attempts=5,
        min_backoff_s=0.0,
        max_backoff_s=0.01,
    ) as client:
        records = client.fetch_window_search(
            product=PRODUCTS["credit_card"],
            date_min=date(2025, 5, 1),
            date_max=date(2025, 5, 1),
        )

    assert len(records) == 1
    assert records[0]["complaint_id"] == "2001"
    assert route.call_count == 4


@respx.mock
def test_adaptive_window_splitting_avoids_10k_pagination_cap() -> None:
    def responder(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        dmin = params["date_received_min"]
        dmax = params["date_received_max"]
        if dmin == "2025-05-01" and dmax == "2025-05-10":
            # Exceeds 9,500 threshold -> client must split into two sub-windows
            return httpx.Response(
                200,
                json={
                    "hits": {
                        "total": {"value": 12000, "relation": "eq"},
                        "hits": [_make_hit("9999", "2025-05-10T00:00:00.000Z", 1746835200000)],
                    }
                },
            )
        if dmin == "2025-05-01" and dmax == "2025-05-05":
            return httpx.Response(
                200,
                json={
                    "hits": {
                        "total": {"value": 1, "relation": "eq"},
                        "hits": [_make_hit("3001", "2025-05-03T12:00:00.000Z", 1746273600000)],
                    }
                },
            )
        if dmin == "2025-05-06" and dmax == "2025-05-10":
            return httpx.Response(
                200,
                json={
                    "hits": {
                        "total": {"value": 1, "relation": "eq"},
                        "hits": [_make_hit("3002", "2025-05-08T12:00:00.000Z", 1746705600000)],
                    }
                },
            )
        raise AssertionError(f"Unexpected window requested: {dmin}..{dmax}")

    route = respx.get(BASE_URL).mock(side_effect=responder)

    with CFPBClient(
        page_size=10,
        max_window_hits=9500,
        min_backoff_s=0.0,
        max_backoff_s=0.01,
    ) as client:
        records = client.fetch_window_search(
            product=PRODUCTS["checking_savings"],
            date_min=date(2025, 5, 1),
            date_max=date(2025, 5, 10),
        )

    ids = sorted(r["complaint_id"] for r in records)
    assert ids == ["3001", "3002"]
    assert route.call_count == 3


@respx.mock
def test_csv_scroll_export_normalizes_headers_and_none_sentinels() -> None:
    csv_body = (
        "Date received,Product,Sub-product,Issue,Sub-issue,Company public response,"
        "Company,State,ZIP code,Tags,Submitted via,Date sent to company,"
        "Company response to consumer,Timely response?,Complaint ID\r\n"
        '2025-05-01T04:03:56.000Z,"Money transfer, virtual currency, or money service",'
        'Mobile or digital wallet,Fraud or scam,None,None,"Paypal Holdings, Inc",'
        "CA,91101,None,Web,2025-05-01T04:57:13.000Z,Closed with monetary relief,Yes,13277387\r\n"
        '2025-05-01T05:46:33.000Z,"Money transfer, virtual currency, or money service",'
        'Mobile or digital wallet,Unauthorized transactions,None,None,"Block, Inc.",'
        "None,XXXXX,Older American,Web,2025-05-21T17:25:43.000Z,Closed with explanation,Yes,13277085\r\n"
    )
    respx.get(BASE_URL).mock(
        return_value=httpx.Response(200, text=csv_body, headers={"content-type": "text/csv"})
    )

    with CFPBClient(min_backoff_s=0.0, max_backoff_s=0.01) as client:
        records = client.fetch_window_export(
            product=PRODUCTS["money_transfer"],
            date_min=date(2025, 5, 1),
            date_max=date(2025, 5, 1),
        )

    assert len(records) == 2
    assert records[0]["complaint_id"] == "13277387"
    assert records[0]["sub_issue"] is None
    assert records[0]["tags"] is None
    assert records[0]["company_response"] == "Closed with monetary relief"
    assert records[1]["state"] is None
    assert records[1]["zip_code"] == "XXXXX"
    assert records[1]["tags"] == "Older American"


@respx.mock
def test_csv_scroll_export_splits_window_when_exceeding_download_limit() -> None:
    header = (
        "Date received,Product,Sub-product,Issue,Sub-issue,Company public response,"
        "Company,State,ZIP code,Tags,Submitted via,Date sent to company,"
        "Company response to consumer,Timely response?,Complaint ID\r\n"
    )

    def responder(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        dmin = params["date_received_min"]
        dmax = params["date_received_max"]
        if dmin == "2024-01-01" and dmax == "2024-01-10":
            return httpx.Response(
                400,
                json={"size": ["Result set of 120000 exceeds the export limit of 100000"]},
            )
        cid = "5001" if dmin == "2024-01-01" else "5002"
        dt = "2024-01-03T10:00:00.000Z" if cid == "5001" else "2024-01-08T10:00:00.000Z"
        row = (
            f'{dt},Credit card,General-purpose credit card or charge card,Fees or interest,'
            f'None,None,CITIBANK,NY,10001,None,Web,{dt},Closed with explanation,Yes,{cid}\r\n'
        )
        return httpx.Response(200, text=header + row)

    respx.get(BASE_URL).mock(side_effect=responder)

    with CFPBClient(min_backoff_s=0.0, max_backoff_s=0.01) as client:
        records = client.fetch_window_export(
            product=PRODUCTS["credit_card"],
            date_min=date(2024, 1, 1),
            date_max=date(2024, 1, 10),
        )

    assert sorted(r["complaint_id"] for r in records) == ["5001", "5002"]


def test_parse_export_csv_text_strips_utf8_bom() -> None:
    bom_csv = (
        "\ufeffDate received,Product,Company,Complaint ID\r\n"
        "2025-05-01T10:00:00.000Z,Credit card,CITIBANK,7001\r\n"
    )
    records = parse_export_csv_text(bom_csv)
    assert len(records) == 1
    assert records[0]["date_received"] == "2025-05-01T10:00:00.000Z"
    assert records[0]["complaint_id"] == "7001"


@respx.mock
def test_search_after_continues_past_10k_when_total_relation_is_gte() -> None:
    page1 = {
        "hits": {
            "total": {"value": 2, "relation": "gte"},
            "hits": [
                _make_hit("6001", "2025-05-01T12:00:00.000Z", 1746100800000),
                _make_hit("6002", "2025-05-01T11:00:00.000Z", 1746097200000),
            ],
        }
    }
    page2 = {
        "hits": {
            "total": {"value": 2, "relation": "gte"},
            "hits": [
                _make_hit("6003", "2025-05-01T10:00:00.000Z", 1746093600000),
            ],
        }
    }
    route = respx.get(BASE_URL).mock(
        side_effect=[httpx.Response(200, json=page1), httpx.Response(200, json=page2)]
    )

    with CFPBClient(page_size=2, min_backoff_s=0.0, max_backoff_s=0.01) as client:
        records = client.fetch_window_search(
            product=PRODUCTS["credit_card"],
            date_min=date(2025, 5, 1),
            date_max=date(2025, 5, 1),
        )

    assert [r["complaint_id"] for r in records] == ["6001", "6002", "6003"]
    assert route.call_count == 2


@respx.mock
def test_client_honors_retry_after_header_on_429(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr("time.sleep", lambda secs: slept.append(float(secs)))

    ok_payload = {
        "hits": {
            "total": {"value": 1, "relation": "eq"},
            "hits": [_make_hit("6101", "2025-05-01T12:00:00.000Z", 1746100800000)],
        }
    }
    respx.get(BASE_URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "12"}, text="throttled"),
            httpx.Response(200, json=ok_payload),
        ]
    )

    with CFPBClient(min_backoff_s=0.01, max_backoff_s=60.0) as client:
        records = client.fetch_window_search(
            product=PRODUCTS["credit_card"],
            date_min=date(2025, 5, 1),
            date_max=date(2025, 5, 1),
        )

    assert len(records) == 1
    assert any(s >= 12.0 for s in slept)


def test_write_partitioned_jsonl_blocks_path_traversal_and_malformed_dates(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    malicious_records = [
        _make_hit("9001", "/../../etc", 1)["_source"],
        _make_hit("9002", "05/01/2025", 2)["_source"],
    ]
    counts = write_partitioned_jsonl(
        records=malicious_records,
        product_slug="money_transfer",
        raw_dir=raw_dir,
    )
    assert counts == {"unknown": 2}
    unknown_file = raw_dir / "product=money_transfer" / "year_month=unknown" / "complaints.jsonl"
    assert unknown_file.exists()
    assert not (raw_dir / "complaints.jsonl").exists()

    with pytest.raises(ValueError, match="product_slug"):
        write_partitioned_jsonl(records=malicious_records, product_slug="../escape", raw_dir=raw_dir)


def test_iter_date_windows_rejects_invalid_bounds() -> None:
    with pytest.raises(ValueError, match="window_days"):
        _iter_date_windows(date(2025, 1, 1), date(2025, 1, 10), 0)
    with pytest.raises(ValueError, match="start"):
        _iter_date_windows(date(2025, 2, 1), date(2025, 1, 1), 10)


def test_atomic_partitioned_jsonl_and_idempotent_rerun(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    state_file = tmp_path / "state" / "watermarks.json"
    sample_records = [
        _make_hit("8001", "2025-05-01T10:00:00.000Z", 1)["_source"],
        _make_hit("8002", "2025-05-15T10:00:00.000Z", 2)["_source"],
        _make_hit("8003", "2025-06-02T10:00:00.000Z", 3)["_source"],
    ]

    written_first = write_partitioned_jsonl(
        records=sample_records,
        product_slug="money_transfer",
        raw_dir=raw_dir,
    )
    assert sorted(written_first.keys()) == ["2025-05", "2025-06"]
    assert written_first["2025-05"] == 2
    assert written_first["2025-06"] == 1

    # No leftover temporary files from atomic write-then-rename
    assert list(raw_dir.rglob("*.tmp")) == []

    # Re-writing an overlapping batch (duplicate 8001 plus new 8004) should deduplicate cleanly
    overlap_records = [
        _make_hit("8001", "2025-05-01T10:00:00.000Z", 1)["_source"],
        _make_hit("8004", "2025-05-20T10:00:00.000Z", 4)["_source"],
    ]
    write_partitioned_jsonl(
        records=overlap_records,
        product_slug="money_transfer",
        raw_dir=raw_dir,
    )
    may_file = raw_dir / "product=money_transfer" / "year_month=2025-05" / "complaints.jsonl"
    lines = [json.loads(line) for line in may_file.read_text().splitlines() if line.strip()]
    assert sorted(r["complaint_id"] for r in lines) == ["8001", "8002", "8004"]

    # Watermark idempotency via run_backfill_window using mocked search API
    with respx.mock:
        respx.get(BASE_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "hits": {
                        "total": {"value": 2, "relation": "eq"},
                        "hits": [
                            _make_hit("8001", "2025-05-01T10:00:00.000Z", 1),
                            _make_hit("8002", "2025-05-15T10:00:00.000Z", 2),
                        ],
                    }
                },
            )
        )
        with CFPBClient(min_backoff_s=0.0, max_backoff_s=0.01) as client:
            res1 = run_backfill_window(
                client=client,
                product_slug="money_transfer",
                date_min=date(2025, 5, 1),
                date_max=date(2025, 5, 31),
                raw_dir=raw_dir,
                state_path=state_file,
                mode="search",
                force=True,
            )
            res2 = run_backfill_window(
                client=client,
                product_slug="money_transfer",
                date_min=date(2025, 5, 1),
                date_max=date(2025, 5, 31),
                raw_dir=raw_dir,
                state_path=state_file,
                mode="search",
                force=False,
            )

    assert res1["fetched"] == 2
    assert res2["skipped"] is True
    watermarks = load_watermarks(state_file)
    assert "money_transfer:2025-05-01:2025-05-31" in watermarks
