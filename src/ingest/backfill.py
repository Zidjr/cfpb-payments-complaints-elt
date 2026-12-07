"""Partitioned atomic JSONL writer and watermarked CFPB API backfill runner."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from collections import defaultdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from src.ingest.cfpb_client import PRODUCTS, CFPBClient

logger = logging.getLogger(__name__)

_PRODUCT_SLUG_RE = re.compile(r"^[a-z0-9_]+$")
_YEAR_MONTH_RE = re.compile(r"^\d{4}-\d{2}$")


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


def load_watermarks(state_path: Path) -> dict[str, Any]:
    if not state_path.exists():
        return {}
    return json.loads(state_path.read_text(encoding="utf-8"))


def save_watermarks(state_path: Path, watermarks: dict[str, Any]) -> None:
    _atomic_write_text(state_path, json.dumps(watermarks, indent=2, sort_keys=True))


def write_partitioned_jsonl(
    records: list[dict[str, Any]],
    product_slug: str,
    raw_dir: Path,
) -> dict[str, int]:
    """Merge records into Hive-partitioned JSONL files atomically, deduplicated by complaint_id."""
    if not _PRODUCT_SLUG_RE.fullmatch(product_slug):
        raise ValueError(f"Invalid product_slug '{product_slug}': must match [a-z0-9_]+")

    raw_root = raw_dir.resolve()
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        dt_str = str(rec.get("date_received") or "").strip()
        candidate = dt_str[:7]
        year_month = candidate if _YEAR_MONTH_RE.fullmatch(candidate) else "unknown"
        grouped[year_month].append(rec)

    written_counts: dict[str, int] = {}
    for year_month, new_rows in sorted(grouped.items()):
        part_file = (
            raw_root / f"product={product_slug}" / f"year_month={year_month}" / "complaints.jsonl"
        ).resolve()
        if not part_file.is_relative_to(raw_root):
            raise ValueError(f"Refusing to write outside raw_dir: {part_file}")
        merged: dict[str, dict[str, Any]] = {}

        if part_file.exists():
            for line in part_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                existing = json.loads(line)
                cid = str(existing.get("complaint_id", ""))
                if cid:
                    merged[cid] = existing

        for row in new_rows:
            cid = str(row.get("complaint_id", ""))
            if cid:
                merged[cid] = row

        ordered = [merged[k] for k in sorted(merged.keys())]
        payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + ("\n" if ordered else "")
        _atomic_write_text(part_file, payload)
        written_counts[year_month] = len(ordered)

    return written_counts


def run_backfill_window(
    client: CFPBClient,
    product_slug: str,
    date_min: date,
    date_max: date,
    raw_dir: Path = Path("data/raw"),
    state_path: Path = Path("data/state/watermarks.json"),
    mode: str = "csv",
    force: bool = False,
) -> dict[str, Any]:
    """Fetch and atomically persist a single product/date window with watermark idempotency."""
    if product_slug not in PRODUCTS:
        raise ValueError(f"Unknown product_slug '{product_slug}'. Expected one of {sorted(PRODUCTS)}")

    window_key = f"{product_slug}:{date_min.isoformat()}:{date_max.isoformat()}"
    watermarks = load_watermarks(state_path)
    if window_key in watermarks and not force:
        return {"window_key": window_key, "skipped": True, "fetched": 0, "partitions": {}}

    product_name = PRODUCTS[product_slug]
    if mode == "search":
        records = client.fetch_window_search(product_name, date_min, date_max)
    elif mode == "csv":
        records = client.fetch_window_export(product_name, date_min, date_max)
    else:
        raise ValueError(f"Unsupported mode '{mode}'. Use 'csv' or 'search'.")

    partitions = write_partitioned_jsonl(records=records, product_slug=product_slug, raw_dir=raw_dir)
    watermarks[window_key] = {
        "product_slug": product_slug,
        "date_min": date_min.isoformat(),
        "date_max": date_max.isoformat(),
        "mode": mode,
        "fetched": len(records),
        "partitions": partitions,
        "updated_at": datetime.now(UTC).isoformat(),
    }
    save_watermarks(state_path, watermarks)
    return {
        "window_key": window_key,
        "skipped": False,
        "fetched": len(records),
        "partitions": partitions,
    }


def _iter_date_windows(start: date, end: date, window_days: int) -> list[tuple[date, date]]:
    if window_days < 1:
        raise ValueError(f"window_days must be >= 1, got {window_days}")
    if start > end:
        raise ValueError(f"start ({start.isoformat()}) must be <= end ({end.isoformat()})")
    windows: list[tuple[date, date]] = []
    cur = start
    while cur <= end:
        nxt = min(end, cur + timedelta(days=window_days - 1))
        windows.append((cur, nxt))
        cur = nxt + timedelta(days=1)
    return windows


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill CFPB payments & digital banking complaints.")
    parser.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="End date YYYY-MM-DD")
    parser.add_argument("--products", nargs="+", default=list(PRODUCTS.keys()), choices=list(PRODUCTS.keys()))
    parser.add_argument("--mode", choices=["csv", "search"], default="csv")
    parser.add_argument("--window-days", type=int, default=180, help="Days per API window")
    parser.add_argument("--sleep-s", type=float, default=32.0, help="Delay between CSV export calls (CFPB 2/min limit)")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--state-path", type=Path, default=Path("data/state/watermarks.json"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    start_date = date.fromisoformat(args.start)
    end_date = date.fromisoformat(args.end)
    windows = _iter_date_windows(start_date, end_date, args.window_days)

    total_fetched = 0
    with CFPBClient(export_split_delay_s=args.sleep_s if args.mode == "csv" else 0.0) as client:
        for idx, (slug, (w_start, w_end)) in enumerate(
            [(p, w) for p in args.products for w in windows]
        ):
            res = run_backfill_window(
                client=client,
                product_slug=slug,
                date_min=w_start,
                date_max=w_end,
                raw_dir=args.raw_dir,
                state_path=args.state_path,
                mode=args.mode,
                force=args.force,
            )
            logger.info("Window %s -> skipped=%s fetched=%d", res["window_key"], res["skipped"], res["fetched"])
            total_fetched += int(res["fetched"])
            if not res["skipped"] and args.mode == "csv" and idx < len(args.products) * len(windows) - 1:
                time.sleep(args.sleep_s)

    logger.info("Backfill complete. Total fetched: %d", total_fetched)


if __name__ == "__main__":
    main()
