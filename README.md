# RTE Load Forecast (`rte-load-forecast`)

Day-ahead (`t+24h`) French national electricity load forecasting (`consommation` in MW) using RTE éCO2mix, Open-Meteo weather forecasts, and official French public holidays.

## Project Structure
- `data/raw/` — Immutable API snapshots (excluded from Git; verified via SHA-256)
- `src/rte_load_forecast/` — Importable package (`ingest.py`, `dataset.py`, and later `metrics.py`, `pipeline.py`, `training.py`, `prediction.py`, `api.py`)
- `references/data_source.md` — API endpoints, field roles, and snapshot provenance
- `reports/` — Machine-readable inspection outputs (`data_overview.json`) and TP summaries
- `tests/` — Pytest unit and contract tests (TP04)
- `deploy/` — Kubernetes manifests (TP07)

## Setup & Reproduction (Python 3.12 + uv)
```cmd
uv sync --locked
uv run python -c "import pandas, requests, rte_load_forecast; print(rte_load_forecast.__file__)"
