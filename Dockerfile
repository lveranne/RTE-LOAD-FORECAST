FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.6 /uv /bin/uv

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/
COPY artifacts/serving/ ./artifacts/serving/

RUN uv sync --locked --no-dev

ENV APP_VERSION=v1
ENV MODEL_DIR=/app/artifacts/serving

EXPOSE 8000

CMD ["uv", "run", "--no-sync", "uvicorn", "rte_load_forecast.api:app", "--host", "0.0.0.0", "--port", "8000"]