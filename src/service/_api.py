import json
import logging
import os
import sqlite3
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from flasgger import Swagger
from flask import Flask, jsonify, request

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.service.inference import DirectionInferenceEngine
from src.service.schemas import (
    ValidationRejectError,
    parse_batch_payload,
    parse_predict_request,
)

from src.service.live_client import LiveSourceError, fetch_live_window_batch


class JsonFormatter(logging.Formatter):
    def format(self, record):
        log_record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
            "module": record.module,
        }
        if hasattr(record, "extra_data"):
            log_record.update(record.extra_data)
        return json.dumps(log_record, ensure_ascii=False)


handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())
logger = logging.getLogger("marketscreener_api")
logger.setLevel(os.getenv("MS_LOG_LEVEL", "INFO"))
if not logger.handlers:
    logger.addHandler(handler)

app = Flask(__name__)
swagger = Swagger(app)

# Конфигурация из ENV
MODE = os.getenv("MS_ENV", "DRY_RUN")
ACTIVE_MODEL_TAG = os.getenv("MS_ACTIVE_MODEL_TAG", "v1.0.0")
ENABLED_TFS = [tf.strip() for tf in os.getenv("MS_ENABLED_TIMEFRAMES", "1m").split(",") if tf.strip()]
STATE_DB_PATH = os.getenv("MS_STATE_DB_PATH", str(PROJECT_ROOT / "state/idempotency.sqlite"))
MANIFEST_PATH = os.getenv("MS_MANIFEST_PATH", str(PROJECT_ROOT / "manifests/model_1m_manifest.json"))

# Состояние загруженных моделей и движка инференса
LOADED_MODELS: dict[str, dict] = {}
ENGINE: DirectionInferenceEngine | None = None


def init_state_db() -> None:
    db_path = Path(STATE_DB_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS processed_windows (
                idempotency_key TEXT PRIMARY KEY,
                created_at TEXT,
                response_json TEXT
            )
        """)


def load_artifacts(manifest_path: str | Path | None = None) -> None:
    """Загрузка версионированного артефакта модели и манифеста при старте."""
    global ENGINE
    target_manifest = manifest_path or MANIFEST_PATH
    ENGINE = DirectionInferenceEngine.from_manifest(target_manifest)
    LOADED_MODELS["1m"] = {
        "model_version": ENGINE.model_version,
        "feature_schema_version": ENGINE.feature_schema_version,
        "include_rd": ENGINE.include_rd,
        "ready": True,
    }
    logger.info(
        "Artifacts loaded",
        extra={
            "extra_data": {
                "loaded_tfs": list(LOADED_MODELS.keys()),
                "model_version": ENGINE.model_version,
                "feature_schema_version": ENGINE.feature_schema_version,
                "include_rd": ENGINE.include_rd,
                "mode": MODE,
            }
        },
    )


def reject_response(
    trace_id: str,
    code: str,
    message: str,
    symbol: str | None = None,
    tf: str | None = None,
    window_end_ts: int | str | None = None,
    http_status: int = 422,
):
    """Формирует строгий диагностический отказ без генерации искусственного сигнала."""
    now_iso = datetime.now(timezone.utc).isoformat()
    model_info = LOADED_MODELS.get(tf or "1m", {})
    model_ver = model_info.get("model_version")
    schema_ver = model_info.get("feature_schema_version")

    payload = {
        "contract_version": "1.0.0",
        "trace_id": trace_id,
        "status": "REJECTED",
        "diagnostic_code": code,
        "diagnostic_message": message,
        "mode": MODE,
        "symbol": symbol,
        "timeframe": tf or "1m",
        "windowEndTimestamp": window_end_ts,
        "generatedAt": now_iso,
        "predicted_turn_event": None,
        "event_probabilities": None,
        "predicted_turn_state": None,
        "state_probabilities": None,
        "model_version": model_ver,
        "feature_schema_version": schema_ver,
        "versions": {
            "feature_schema_version": schema_ver,
            "model_version": model_ver,
        },
        "result": None,
    }
    logger.warning(
        "Diagnostic rejection",
        extra={
            "extra_data": {
                "trace_id": trace_id,
                "code": code,
                "symbol": symbol,
                "tf": tf,
            }
        },
    )
    return jsonify(payload), http_status


@app.route("/health", methods=["GET"])
def health():
    """Liveness probe
    ---
    responses:
      200:
        description: Service process is alive
    """
    return jsonify({"status": "UP", "mode": MODE}), 200


@app.route("/ready", methods=["GET"])
def ready():
    """Readiness probe
    ---
    responses:
      200:
        description: Models and schemas loaded successfully
      503:
        description: Artifacts missing or version mismatch
    """
    if ENGINE is None or not LOADED_MODELS or not all(m.get("ready") for m in LOADED_MODELS.values()):
        return jsonify({"status": "NOT_READY", "reason": "Models not loaded"}), 503
    return jsonify(
        {
            "status": "READY",
            "mode": MODE,
            "active_tag": ACTIVE_MODEL_TAG,
            "loaded_timeframes": list(LOADED_MODELS.keys()),
            "model_version": ENGINE.model_version,
            "feature_schema_version": ENGINE.feature_schema_version,
            "include_rd": ENGINE.include_rd,
        }
    ), 200


@app.route("/state/reset", methods=["POST"])
def reset_state():
    """Сброс состояния сглаживателя (для тестов или при явном рестарте потока)
    ---
    parameters:
      - name: body
        in: body
        required: false
        schema:
          type: object
          properties:
            symbol:
              type: string
              example: "BTCUSDT"
    responses:
      200:
        description: Smoother state cleared
    """
    data = request.get_json(silent=True) or {}
    symbol = data.get("symbol") if isinstance(data, dict) else None
    if ENGINE is not None:
        ENGINE.reset_state(symbol=symbol)
    return jsonify({"status": "OK", "reset_symbol": symbol or "ALL"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    """Инференс состояния направления рынка по закрытому окну [64][6] на 1m
    ---
    parameters:
      - name: body
        in: body
        required: true
        schema:
          type: object
          properties:
            symbol:
              type: string
              example: "BTCUSDT"
            tf:
              type: string
              example: "1m"
            windowEndTimestamp:
              type: integer
              example: 1793145540000
            schema_version:
              type: string
              example: "1.1.0"
            window:
              type: array
              description: "Матрица [64][6] (rd_value, open, high, low, close, volume), от старых баров к новым"
    responses:
      200:
        description: Успешный прогноз или идемпотентный повтор
      422:
        description: Диагностический отказ (WARMUP, неполное/устаревшее окно, несовпадение версий)
      503:
        description: Модель не загружена
    """
    start_time = time.perf_counter()
    trace_id = f"req-{uuid.uuid4().hex[:12]}"
    received_at_ms = int(time.time() * 1000)
    data = request.get_json(silent=True)

    if ENGINE is None:
        return reject_response(
            trace_id,
            "MODEL_NOT_LOADED",
            "Model engine is not initialized",
            http_status=503,
        )

    try:
        req = parse_predict_request(data, received_at_ms=received_at_ms)
    except ValidationRejectError as err:
        sym = data.get("symbol") if isinstance(data, dict) else None
        tf = (data.get("tf") or data.get("timeframe")) if isinstance(data, dict) else None
        ts_raw = (data.get("windowEndTimestamp") or data.get("window_close_time")) if isinstance(data, dict) else None
        return reject_response(
            trace_id,
            err.code,
            err.message,
            symbol=sym,
            tf=tf,
            window_end_ts=ts_raw,
            http_status=err.http_status,
        )

    # Проверка идемпотентности по ключу (symbol, tf, windowEndTimestamp)
    idem_key = f"{req.symbol}:{req.tf}:{req.window_end_timestamp}" if req.window_end_timestamp is not None else None
    if idem_key is not None and Path(STATE_DB_PATH).exists():
        with sqlite3.connect(STATE_DB_PATH) as conn:
            cur = conn.execute(
                "SELECT response_json FROM processed_windows WHERE idempotency_key = ?",
                (idem_key,),
            )
            row = cur.fetchone()
            if row:
                cached = json.loads(row[0])
                cached["diagnostic_code"] = "DUPLICATE_WINDOW_IDEMPOTENT_REPLAY"
                cached["trace_id"] = trace_id
                return jsonify(cached), 200

    try:
        response_payload = ENGINE.predict(req, mode=MODE)
    except ValidationRejectError as err:
        return reject_response(
            trace_id,
            err.code,
            err.message,
            symbol=req.symbol,
            tf=req.tf,
            window_end_ts=req.window_end_timestamp,
            http_status=err.http_status,
        )

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    response_payload["trace_id"] = trace_id
    response_payload["latency_ms"] = latency_ms

    if idem_key is not None:
        init_state_db()
        with sqlite3.connect(STATE_DB_PATH) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO processed_windows (idempotency_key, created_at, response_json) VALUES (?, ?, ?)",(idem_key, response_payload["generatedAt"], json.dumps(response_payload)),
            )
        logger.info(
            "Inference completed",
                extra={
                    "extra_data": {
                    "trace_id": trace_id,
                    "symbol": req.symbol,
                    "tf": req.tf,
                    "pred": response_payload["predicted_turn_state"],
                    "latency_ms": latency_ms,
                }
            },
        )
    return jsonify(response_payload), 200

@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """Пакетный инференс по контракту MarketScreener model-window-64x6-v1"""
    start_time = time.perf_counter()
    trace_id = f"batch-{uuid.uuid4().hex[:12]}"
    received_at_ms = int(time.time() * 1000)
    data = request.get_json(silent=True)

    if ENGINE is None:
        return reject_response(
            trace_id,
            "MODEL_NOT_LOADED",
            "Model engine is not initialized",
            http_status=503,
        )

    try:
        generated_at, items = parse_batch_payload(data, received_at_ms=received_at_ms)
    except ValidationRejectError as err:
        return reject_response(
            trace_id,
            err.code,
            err.message,
            http_status=err.http_status,
        )

    if not items:
        return jsonify(
            {
                "contract_version": "1.0.0",
                "source_contract_version": "model-window-64x6-v1",
                "trace_id": trace_id,
                "status": "OK",
                "diagnostic_code": "EMPTY_ITEMS_BATCH",
                "mode": MODE,
                "timeframe": "1m",
                "sourceGeneratedAt": generated_at,
                "generatedAt": datetime.now(timezone.utc).isoformat(),
                "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
                "model_version": ENGINE.model_version,
                "feature_schema_version": ENGINE.feature_schema_version,
                "count": 0,
                "results": [],
            }
        ), 200

    results = []
    for item in items:
        sym = item.get("symbol") if isinstance(item, dict) else None
        raw_ts = item.get("windowEndTimestamp") if isinstance(item, dict) else None
        item_status = str(item.get("status") or "").upper() if isinstance(item, dict) else ""

        if item_status == "WARMUP":
            results.append(
                {
                    "status": "REJECTED",
                    "diagnostic_code": "SOURCE_WARMUP",
                    "symbol": sym,
                    "timeframe": "1m",
                    "windowEndTimestamp": raw_ts,
                    "predicted_turn_event": None,
                    "event_probabilities": None,
                    "predicted_turn_state": None,
                    "state_probabilities": None,
                    "model_version": ENGINE.model_version,
                    "feature_schema_version": ENGINE.feature_schema_version,
                }
            )
            continue

        normalized_item = {
            "symbol": sym,
            "tf": "1m",
            "windowEndTimestamp": raw_ts,
            "schema_version": item.get("schema_version") if isinstance(item, dict) else None,
            "window": (item.get("features") if item.get("features") is not None else item.get("window"))
            if isinstance(item, dict)
            else None,
        }

        try:
            req = parse_predict_request(normalized_item, received_at_ms=received_at_ms)
            pred = ENGINE.predict(req, mode=MODE)
            results.append(pred)
        except ValidationRejectError as err:
            results.append(
                {
                    "status": "REJECTED",
                    "diagnostic_code": err.code,
                    "diagnostic_message": err.message,
                    "symbol": sym,
                    "timeframe": "1m",
                    "windowEndTimestamp": raw_ts,
                    "predicted_turn_event": None,
                    "event_probabilities": None,
                    "predicted_turn_state": None,
                    "state_probabilities": None,
                    "model_version": ENGINE.model_version,
                    "feature_schema_version": ENGINE.feature_schema_version,
                }
            )

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    return jsonify(
        {
            "contract_version": "1.0.0",
            "source_contract_version": "model-window-64x6-v1",
            "trace_id": trace_id,
            "status": "OK",
            "diagnostic_code": None,
            "mode": MODE,
            "timeframe": "1m",
            "sourceGeneratedAt": generated_at,
            "generatedAt": datetime.now(timezone.utc).isoformat(),
            "latency_ms": latency_ms,
            "model_version": ENGINE.model_version,
            "feature_schema_version": ENGINE.feature_schema_version,
            "count": len(results),
            "results": results,
        }
    ), 200

@app.route("/predict/pull", methods=["POST"])
def predict_pull():
    """Забирает актуальное окно по Basic Auth из MS_SOURCE_API_URL и выполняет инференс"""
    start_time = time.perf_counter()
    trace_id = f"pull-{uuid.uuid4().hex[:12]}"

    if ENGINE is None:
        return reject_response(trace_id, "MODEL_NOT_LOADED", "Model engine is not initialized", http_status=503)

    body = request.get_json(silent=True) or {}
    override_url = body.get("url") if isinstance(body, dict) else None

    try:
        data, received_at_ms = fetch_live_window_batch(url=override_url)
    except LiveSourceError as err:
        return reject_response(trace_id, err.code, err.message, http_status=err.http_status)

    # Опциональная фиксация ответа API с временем получения (требование ТЗ от 16.12)
    log_dir = os.getenv("MS_LIVE_CAPTURE_DIR")
    if log_dir:
        out_dir = Path(log_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        capture_file = out_dir / f"snapshot_{received_at_ms}_{trace_id}.json"
        capture_file.write_text(
            json.dumps({"received_at_ms": received_at_ms, "payload": data}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    try:
        generated_at, items = parse_batch_payload(data, received_at_ms=received_at_ms)
    except ValidationRejectError as err:
        return reject_response(trace_id, err.code, err.message, http_status=err.http_status)

    if not items:
        return jsonify(
            {
                "contract_version": "1.0.0",
                "source_contract_version": "model-window-64x6-v1",
                "trace_id": trace_id,
                "status": "OK",
                "diagnostic_code": "EMPTY_ITEMS_BATCH",
                "mode": MODE,
                "timeframe": "1m",
                "sourceGeneratedAt": generated_at,
                "receivedAtMs": received_at_ms,
                "generatedAt": datetime.now(timezone.utc).isoformat(),
                "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
                "model_version": ENGINE.model_version,
                "feature_schema_version": ENGINE.feature_schema_version,
                "count": 0,
                "results": [],
            }
        ), 200

    results = []
    for item in items:
        sym = item.get("symbol") if isinstance(item, dict) else None
        raw_ts = item.get("windowEndTimestamp") if isinstance(item, dict) else None
        item_status = str(item.get("status") or "").upper() if isinstance(item, dict) else ""

        if item_status == "WARMUP":
            results.append(
                {
                    "status": "REJECTED",
                    "diagnostic_code": "SOURCE_WARMUP",
                    "symbol": sym,
                    "timeframe": "1m",
                    "windowEndTimestamp": raw_ts,
                    "predicted_turn_event": None,
                    "event_probabilities": None,
                    "predicted_turn_state": None,
                    "state_probabilities": None,
                    "model_version": ENGINE.model_version,
                    "feature_schema_version": ENGINE.feature_schema_version,
                }
            )
            continue

        normalized_item = {
            "symbol": sym,
            "tf": "1m",
            "windowEndTimestamp": raw_ts,
            "schema_version": item.get("schema_version") if isinstance(item, dict) else None,
            "window": (item.get("features") if item.get("features") is not None else item.get("window"))
            if isinstance(item, dict)
            else None,
        }

        try:
            req = parse_predict_request(normalized_item, received_at_ms=received_at_ms)
            pred = ENGINE.predict(req, mode=MODE)
            results.append(pred)
        except ValidationRejectError as err:
            results.append(
                {
                    "status": "REJECTED",
                    "diagnostic_code": err.code,
                    "diagnostic_message": err.message,
                    "symbol": sym,
                    "timeframe": "1m",
                    "windowEndTimestamp": raw_ts,
                    "predicted_turn_event": None,
                    "event_probabilities": None,
                    "predicted_turn_state": None,
                    "state_probabilities": None,
                    "model_version": ENGINE.model_version,
                    "feature_schema_version": ENGINE.feature_schema_version,
                }
            )

    return jsonify(
        {
            "contract_version": "1.0.0",
            "source_contract_version": "model-window-64x6-v1",
            "trace_id": trace_id,
            "status": "OK",
            "diagnostic_code": None,
            "mode": MODE,
            "timeframe": "1m",
            "sourceGeneratedAt": generated_at,
            "receivedAtMs": received_at_ms,
            "generatedAt": datetime.now(timezone.utc).isoformat(),
            "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
            "model_version": ENGINE.model_version,
            "feature_schema_version": ENGINE.feature_schema_version,
            "count": len(results),
            "results": results,
        }
    ), 200


def main() -> None:
    init_state_db()
    load_artifacts()
    host = os.getenv("MS_API_HOST", "0.0.0.0")
    port = int(os.getenv("MS_API_PORT", "8080"))
    app.run(host=host, port=port)

if __name__ == "__main__":
    main()
