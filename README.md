# RTE Load Forecast — End-to-End MLOps Pipeline

An end-to-end MLOps pipeline for **hourly French national electricity load forecasting** (`consommation` in MW, `Europe/Paris` timezone), combining weather and public holiday features, MLflow experiment tracking, automated testing, secure CI/CD, containerized FastAPI serving, Kubernetes deployment, and Prometheus/Grafana observability.

---

## 1. Architecture & Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Data & Modeling** | Python 3.12, `uv`, `pandas`, `scikit-learn` (`RandomForestRegressor`) |
| **Business Metrics** | WAPE, Peak-Hour MAE, Asymmetric Imbalance Cost |
| **Tracking & Registry** | MLflow (`rf-depth12-n100`, alias `@candidate`) |
| **Quality & Testing** | `pytest` (synthetic fixtures, contract & persistence tests), `ruff`, `pre-commit` |
| **Security & CI/CD** | GitHub Actions, `pip-audit`, Gitleaks, Dependabot |
| **Serving & Containerization** | FastAPI, Pydantic v2, Uvicorn, Docker (`python:3.12-slim` + `uv`) |
| **Orchestration** | Kubernetes (`kubectl` / Docker Desktop) |
| **Observability** | `prometheus-client` (`/metrics`), structured JSON logging, Prometheus v3.2.1, Grafana 11.5.2 |

---

## 2. Repository Structure

```text
RTE-LOAD-FORECAST/
├── artifacts/serving/           # Model bundle (pipeline.joblib, model_info.json)
├── deploy/
│   ├── deployment.yaml          # Kubernetes Deployment manifest (readinessProbe /health)
│   ├── service.yaml             # Kubernetes Service manifest (ClusterIP 80 -> 8000)
│   └── prometheus.yml           # Prometheus scrape config (5s interval)
├── src/rte_load_forecast/
│   ├── pipeline.py              # Feature definitions & scikit-learn pipeline
│   └── api.py                   # FastAPI app (/health, /predict, /metrics) + JSON logs
├── tests/                       # Unit, contract, and persistence tests
├── .dockerignore
├── .pre-commit-config.yaml
├── Dockerfile
├── docker-compose.monitoring.yml
├── pyproject.toml
└── uv.lock
```

---

## 3. Local Setup & Reproducibility

```cmd
git clone https://github.com/lveranne/RTE-LOAD-FORECAST.git
cd RTE-LOAD-FORECAST
uv sync --locked
```

> **Windows / OneDrive Note:** If OneDrive locks `.venv`, pause syncing or point `uv` to a folder outside OneDrive before running `uv sync`:
> `set UV_PROJECT_ENVIRONMENT=C:\venvs\rte-load-forecast`

### Run Quality & Security Checks
```cmd
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv run pip-audit
```

> **Security Provenance (`pip-audit`):** One unresolved transitive advisory on `pillow` is documented as part of the security audit trail (Dependabot is enabled on the repository).

---

## 4. API Serving & Containerization (TP06)

### Build and Run the Docker Image
```cmd
docker build -t rte-load-api:v1 .
docker run --rm -p 8001:8000 --name rte-api rte-load-api:v1
```

### Verify Endpoints
* **Health check:**
  ```cmd
  curl http://127.0.0.1:8001/health
  ```
  Expected response: `{"status":"ok","model_version":"random_forest_depth12","app_version":"v1"}`

* **Valid prediction (`200 OK`):**
  ```cmd
  curl -X POST http://127.0.0.1:8001/predict -H "Content-Type: application/json" -d "{\"temperature_2m\": 8.5, \"wind_speed_100m\": 14.0, \"shortwave_radiation\": 120.0, \"cloud_cover\": 65.0, \"relative_humidity_2m\": 78.0, \"consommation_lag_24h\": 52000.0, \"consommation_lag_168h\": 51500.0, \"is_holiday\": \"0\", \"day_of_week\": \"2\"}"
  ```
  Reference output (exact parity across local, Docker, and Kubernetes): `53691.6223 MW`

* **Invalid input contract (`422 Unprocessable Entity`):**
  ```cmd
  curl -i -X POST http://127.0.0.1:8001/predict -H "Content-Type: application/json" -d "{\"temperature_2m\": 8.5}"
  ```

---

## 5. Kubernetes Deployment & Resilience (TP07)

With Kubernetes enabled in **Docker Desktop** (or a local `kind` cluster):

```cmd
kubectl apply -f deploy/deployment.yaml
kubectl apply -f deploy/service.yaml
kubectl rollout status deployment/rte-load-api
kubectl get pods,svc
```

### Expose the Service Locally
```cmd
kubectl port-forward service/rte-load-api 8080:80
```

### Resilience & Rollout Verification (`v1 → v2 → v1`)
```cmd
# Self-healing test (ReplicaSet automatically recreates the deleted pod)
kubectl delete pod <POD_NAME>
kubectl get pods -w

# Rollout to v2 while keeping the model version pinned
kubectl set env deployment/rte-load-api APP_VERSION=v2
kubectl rollout status deployment/rte-load-api
kubectl rollout history deployment/rte-load-api

# Rollback to v1
kubectl rollout undo deployment/rte-load-api
kubectl rollout status deployment/rte-load-api
```

---

## 6. Observability: Prometheus & Grafana (TP08)

The API exposes Prometheus metrics on `GET /metrics` and emits one structured JSON log line per HTTP request (`event`, `method`, `endpoint`, `status_code`, `latency_ms`, `app_version`).

### Start the Monitoring Stack
Keep the `rte-api` container running on port `8001`, then run:
```cmd
docker compose -f docker-compose.monitoring.yml up -d
```

* **Prometheus:** `http://127.0.0.1:9090/targets` (verify `rte-load-api` shows state **`UP`**)
* **Grafana:** `http://127.0.0.1:3000` (credentials: `admin` / `admin`, Prometheus data source URL: `http://prometheus:9090`)

### Dashboard PromQL Queries

* **Error Rate by Status Code (`422` vs. `5xx`, %):**
  ```promql
  100 * sum by (status_code) (rate(rte_api_requests_total{endpoint="/predict",status_code=~"422|5.."}[5m])) / ignoring(status_code) group_left sum(rate(rte_api_requests_total{endpoint="/predict"}[5m]))
  ```
* **Prediction Latency — Median (p50):**
  ```promql
  histogram_quantile(0.50, sum by (le) (rate(rte_api_request_duration_seconds_bucket{endpoint="/predict"}[5m])))
  ```
* **Prediction Latency — 95th Percentile (p95):**
  ```promql
  histogram_quantile(0.95, sum by (le) (rate(rte_api_request_duration_seconds_bucket{endpoint="/predict"}[5m])))
  ```

### Stop the Monitoring Stack
```cmd
docker compose -f docker-compose.monitoring.yml down
```

---

## 7. Author
Lareinne Kouonang (`@lveranne`) — ESILV / S3 Machine Learning Operations (2026)