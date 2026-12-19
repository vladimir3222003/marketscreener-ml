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
    apt-get install -y --no-install-recommends curl libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./
COPY ./src ./src
COPY ./configs ./configs

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir --no-deps .

RUN mkdir -p /app/artifacts /app/manifests /app/state

COPY ./artifacts/ ./artifacts/
COPY ./manifests/ ./manifests/

EXPOSE 5000

HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD curl -f http://localhost:5000/ready || exit 1

CMD ["ms-api"]
