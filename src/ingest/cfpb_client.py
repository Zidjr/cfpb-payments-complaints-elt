"""CFPB Consumer Complaints API v1 client (CC0-1.0 cfpb/ccdb5-api contract)."""

from __future__ import annotations

import csv
import io
import logging
import time
from datetime import date, timedelta
from typing import Any

import httpx
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

BASE_URL = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/"

PRODUCTS: dict[str, str] = {
    "money_transfer": "Money transfer, virtual currency, or money service",
    "credit_card": "Credit card",
    "checking_savings": "Checking or savings account",
}

CSV_HEADER_MAP: dict[str, str] = {
    "Date received": "date_received",
    "Product": "product",
    "Sub-product": "sub_product",
    "Issue": "issue",
    "Sub-issue": "sub_issue",
    "Consumer complaint narrative": "complaint_what_happened",
    "Company public response": "company_public_response",
    "Company": "company",
    "State": "state",
    "ZIP code": "zip_code",
    "Tags": "tags",
    "Consumer consent provided?": "consumer_consent_provided",
    "Submitted via": "submitted_via",
    "Date sent to company": "date_sent_to_company",
    "Company response to consumer": "company_response",
    "Timely response?": "timely",
    "Consumer disputed?": "consumer_disputed",
    "Complaint ID": "complaint_id",
}

NONE_SENTINELS: frozenset[str] = frozenset({"", "None", "N/A", "null", "NULL"})


def _clean_field(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, str):
        stripped = val.strip()
        return None if stripped in NONE_SENTINELS else stripped
    return val


def _normalize_record(raw: dict[str, Any]) -> dict[str, Any]:
    out = {k: _clean_field(v) for k, v in raw.items()}
    if out.get("complaint_id") is not None:
        out["complaint_id"] = str(out["complaint_id"])
    return out


def parse_export_csv_text(csv_text: str) -> list[dict[str, Any]]:
    """Parse CFPB CSV export response into normalized complaint dictionaries."""
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
    records: list[dict[str, Any]] = []
    for row in reader:
        normalized: dict[str, Any] = {}
        for header, raw_val in row.items():
            if header is None:
                continue
            key = CSV_HEADER_MAP.get(header.strip(), header.strip().lower().replace(" ", "_"))
            normalized[key] = _clean_field(raw_val)
        if normalized.get("complaint_id") is not None:
            normalized["complaint_id"] = str(normalized["complaint_id"])
            records.append(normalized)
    return records


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        secs = float(header_value.strip())
        return secs if secs > 0 else None
    except ValueError:
        return None


class _RetryableHTTPStatus(Exception):
    def __init__(self, status_code: int, message: str, retry_after: float | None = None) -> None:
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code
        self.retry_after = retry_after


def _is_retryable(exc: BaseException) -> bool:
    return isinstance(exc, _RetryableHTTPStatus | httpx.TimeoutException | httpx.TransportError)


class CFPBClient:
    """CFPB API v1 client with cursor pagination and adaptive window splitting."""

    def __init__(
        self,
        base_url: str = BASE_URL,
        page_size: int = 100,
        max_window_hits: int = 9500,
        timeout_s: float = 180.0,
        max_attempts: int = 5,
        min_backoff_s: float = 1.0,
        max_backoff_s: float = 65.0,
        export_split_delay_s: float = 0.0,
    ) -> None:
        self.base_url = base_url
        self.page_size = page_size
        self.max_window_hits = max_window_hits
        self.max_attempts = max_attempts
        self.min_backoff_s = min_backoff_s
        self.max_backoff_s = max_backoff_s
        self.export_split_delay_s = export_split_delay_s
        self._client = httpx.Client(
            timeout=timeout_s,
            follow_redirects=True,
            headers={"User-Agent": "cfpb-payments-complaints-elt/0.1"},
        )

    def __enter__(self) -> CFPBClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _get(self, params: dict[str, Any]) -> httpx.Response:
        exp_wait = wait_exponential(
            multiplier=max(self.min_backoff_s, 0.001),
            min=self.min_backoff_s,
            max=self.max_backoff_s,
        )

        def _wait_strategy(retry_state: RetryCallState) -> float:
            exc = retry_state.outcome.exception() if retry_state.outcome else None
            if isinstance(exc, _RetryableHTTPStatus) and exc.retry_after is not None:
                return min(max(exc.retry_after, self.min_backoff_s), max(self.max_backoff_s, exc.retry_after))
            return float(exp_wait(retry_state))

        @retry(
            retry=retry_if_exception(_is_retryable),
            stop=stop_after_attempt(self.max_attempts),
            wait=_wait_strategy,
            reraise=True,
        )
        def _do_request() -> httpx.Response:
            resp = self._client.get(self.base_url, params=params)
            if resp.status_code == 429 or resp.status_code >= 500:
                retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                raise _RetryableHTTPStatus(resp.status_code, resp.text[:200], retry_after=retry_after)
            return resp

        return _do_request()

    def fetch_window_search(
        self,
        product: str,
        date_min: date,
        date_max: date,
    ) -> list[dict[str, Any]]:
        """Fetch complaints in [date_min, date_max] via search_after cursor pagination.

        Splits the date window in half whenever total hits exceed max_window_hits
        so queries stay under CFPB's MAX_PAGINATION_DEPTH = 10,000 cap.
        """
        base_params: dict[str, Any] = {
            "product": product,
            "date_received_min": date_min.isoformat(),
            "date_received_max": date_max.isoformat(),
            "size": self.page_size,
            "sort": "created_date_desc",
            "no_aggs": "true",
            "no_highlight": "true",
        }

        records: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        search_after: str | None = None

        while True:
            params = dict(base_params)
            if search_after is not None:
                params["search_after"] = search_after

            resp = self._get(params)
            resp.raise_for_status()
            payload = resp.json()

            hits_obj = payload.get("hits", {})
            total_obj = hits_obj.get("total", {})
            if isinstance(total_obj, dict):
                total_hits = int(total_obj.get("value", 0))
                total_relation = str(total_obj.get("relation", "eq"))
            else:
                total_hits = int(total_obj or 0)
                total_relation = "eq"

            if search_after is None and total_hits > self.max_window_hits and date_min < date_max:
                mid = date_min + timedelta(days=(date_max - date_min).days // 2)
                logger.info(
                    "Window %s..%s has %d hits (> %d); splitting at %s",
                    date_min,
                    date_max,
                    total_hits,
                    self.max_window_hits,
                    mid,
                )
                left = self.fetch_window_search(product, date_min, mid)
                right = self.fetch_window_search(product, mid + timedelta(days=1), date_max)
                return self._dedup_records(left + right)

            page_hits = hits_obj.get("hits", [])
            if not page_hits:
                break

            for hit in page_hits:
                rec = _normalize_record(hit.get("_source", {}))
                cid = rec.get("complaint_id")
                if cid and cid not in seen_ids:
                    seen_ids.add(cid)
                    records.append(rec)

            if len(page_hits) < self.page_size or (
                total_relation == "eq" and total_hits and len(records) >= total_hits
            ):
                break

            last_sort = page_hits[-1].get("sort")
            if not last_sort or len(last_sort) < 2:
                break
            next_cursor = f"{last_sort[0]}_{last_sort[1]}"
            if next_cursor == search_after:
                break
            search_after = next_cursor

        return records

    def fetch_window_export(
        self,
        product: str,
        date_min: date,
        date_max: date,
    ) -> list[dict[str, Any]]:
        """Fetch complaints via the CFPB CSV export endpoint, splitting automatically on the 100k limit."""
        params: dict[str, Any] = {
            "product": product,
            "date_received_min": date_min.isoformat(),
            "date_received_max": date_max.isoformat(),
            "format": "csv",
            "no_aggs": "true",
        }
        resp = self._get(params)
        if resp.status_code == 400 and "exceeds the export limit" in resp.text.lower() and date_min < date_max:
            mid = date_min + timedelta(days=(date_max - date_min).days // 2)
            logger.info("Export window %s..%s exceeded 100k limit; splitting at %s", date_min, date_max, mid)
            left = self.fetch_window_export(product, date_min, mid)
            if self.export_split_delay_s > 0:
                time.sleep(self.export_split_delay_s)
            right = self.fetch_window_export(product, mid + timedelta(days=1), date_max)
            return self._dedup_records(left + right)

        resp.raise_for_status()
        return self._dedup_records(parse_export_csv_text(resp.text))

    @staticmethod
    def _dedup_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_id: dict[str, dict[str, Any]] = {}
        for rec in records:
            cid = rec.get("complaint_id")
            if cid is not None:
                by_id[str(cid)] = rec
        return list(by_id.values())
