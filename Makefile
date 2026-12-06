.PHONY: setup test lint dbt backfill train app ci clean

setup:
	uv sync --python 3.11

backfill:
	mkdir -p data/raw data/state data/warehouse
	uv run python -m src.ingest.backfill --start 2024-01-01 --end 2025-11-30 --window-days 240

dbt:
	mkdir -p data/warehouse
	DBT_SEND_ANONYMOUS_USAGE_STATS=false uv run --directory dbt_project dbt build --profiles-dir .

dbt-test:
	DBT_SEND_ANONYMOUS_USAGE_STATS=false uv run --directory dbt_project dbt test --profiles-dir .

train:
	uv run python -m src.ml.train

app:
	uv run streamlit run app/streamlit_app.py --server.port 8502

test:
	uv run pytest -v

lint:
	uv run ruff check .
	uv run sqlfluff lint dbt_project/models dbt_project/tests

ci: lint test

clean:
	rm -rf dbt_project/target dbt_project/logs .pytest_cache .ruff_cache
