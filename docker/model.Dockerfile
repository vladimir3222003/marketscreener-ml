ARG PYTHON_VERSION=3.10

FROM python:${PYTHON_VERSION}-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    MS_API_HOST=0.0.0.0 \
    MS_API_PORT=5000 \
    MS_MANIFEST_PATH=/app/manifests/model_1m_manifest.json \
    MS_STATE_DB_PATH=/app/state/idempotency.sqlite

RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./
COPY ./src ./src
COPY ./configs ./configs

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir --no-deps .

RUN mkdir -p /app/data /app/artifacts /app/manifests /app/reports

COPY ./manifests/ ./manifests/

CMD ["ms-train", "--help"]
