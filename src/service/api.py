import json
import logging
import os
import sqlite3
import sys
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from flasgger import Swagger
from flask import Flask, jsonify, request

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.service.inference import DirectionInferenceEngine
from src.service.live_client import LiveSourceError, fetch_live_window_batch
from src.service.schemas import (
    ValidationRejectError,
    normalize_batch_item,
    parse_batch_payload,
    parse_predict_request,
)
from src.service.snapshots import SnapshotWriteError, capture_live_snapshot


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

MODE = os.getenv("MS_ENV", "DRY_RUN")
ACTIVE_MODEL_TAG = os.getenv("MS_ACTIVE_MODEL_TAG", "v1.1.0")
ENABLED_TFS = [tf.strip() for tf in os.getenv("MS_ENABLED_TIMEFRAMES", "1m,5m,15m,1h,4h").split(",") if tf.strip()]
STATE_DB_PATH = os.getenv("MS_STATE_DB_PATH", str(PROJECT_ROOT / "state/idempotency.sqlite"))
MANIFESTS_DIR = Path(os.getenv("MS_MANIFESTS_DIR", str(PROJECT_ROOT / "manifests")))
MANIFEST_PATH = os.getenv("MS_MANIFEST_PATH", "")

LOADED_MODELS: dict[str, dict] = {}
ENGINES: dict[str, DirectionInferenceEngine] = {}


def init_state_db() -> None:
    db_path = Path(STATE_DB_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS processed_windows (
                idempotency_key TEXT PRIMARY KEY,
                created_at TEXT,
                response_json TEXT
            )
        """)


def load_artifacts(manifest_path: str | Path | None = None) -> None:
    """Загружает все доступные версионированные модели для таймфреймов из ENABLED_TFS."""
    ENGINES.clear()
    LOADED_MODELS.clear()

    if manifest_path:
        eng = DirectionInferenceEngine.from_manifest(manifest_path)
        ENGINES[eng.timeframe] = eng
        LOADED_MODELS[eng.timeframe] = {
            "model_version": eng.model_version,
            "feature_schema_version": eng.feature_schema_version,
            "lookback_steps": eng.lookback_steps,
            "bar_duration_ms": eng.bar_duration_ms,
            "include_rd": eng.include_rd,
            "ready": True,
        }
    else:
        for tf in ENABLED_TFS:
            m_path = Path(MANIFEST_PATH) if (tf == "1m" and MANIFEST_PATH) else (MANIFESTS_DIR / f"model_{tf}_manifest.json")
            if m_path.is_file():
                eng = DirectionInferenceEngine.from_manifest(m_path)
                ENGINES[tf] = eng
                LOADED_MODELS[tf] = {
                    "model_version": eng.model_version,
                    "feature_schema_version": eng.feature_schema_version,
                    "lookback_steps": eng.lookback_steps,
                    "bar_duration_ms": eng.bar_duration_ms,
                    "include_rd": eng.include_rd,
                    "ready": True,
                }
            else:
                logger.warning(
                    "Manifest not found for timeframe, skipping",
                    extra={"extra_data": {"tf": tf, "path": str(m_path)}},
                )

    logger.info(
        "Artifacts loaded",
        extra={"extra_data": {"loaded_tfs": list(ENGINES.keys()), "mode": MODE}},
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
    now_iso = datetime.now(timezone.utc).isoformat()
    target_tf = tf or "1m"
    model_info = LOADED_MODELS.get(target_tf, {})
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
        "timeframe": target_tf,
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
        extra={"extra_data": {"trace_id": trace_id, "code": code, "symbol": symbol, "tf": target_tf}},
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
    """Readiness probe (loaded timeframes & models)
    ---
    responses:
      200:
        description: Models and schemas loaded successfully
      503:
        description: Models not loaded
    """
    if not ENGINES or not all(m.get("ready") for m in LOADED_MODELS.values()):
        return jsonify({"status": "NOT_READY", "reason": "Models not loaded"}), 503
    return jsonify(
        {
            "status": "READY",
            "mode": MODE,
            "active_tag": ACTIVE_MODEL_TAG,
            "loaded_timeframes": list(ENGINES.keys()),
            "models": LOADED_MODELS,
        }
    ), 200


@app.route("/state/reset", methods=["POST"])
def reset_state():
    """Сброс состояния каузального сглаживателя (SmootherState)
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
            tf:
              type: string
              example: "1m"
    responses:
      200:
        description: Smoother state cleared
    """
    data = request.get_json(silent=True) or {}
    symbol = data.get("symbol") if isinstance(data, dict) else None
    tf = data.get("tf") if isinstance(data, dict) else None
    targets = [ENGINES[tf]] if (tf and tf in ENGINES) else list(ENGINES.values())
    for eng in targets:
        eng.reset_state(symbol=symbol)
    return jsonify({"status": "OK", "reset_tf": tf or "ALL", "reset_symbol": symbol or "ALL"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    """Одиночный инференс по закрытому окну [lookbackSteps][6]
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
              example: 1797598320000
            schema_version:
              type: string
              example: "1.1.0"
            window:
              type: array
              description: "Матрица [lookbackSteps][6] (rd_value, open, high, low, close, volume)"
    responses:
      200:
        description: Успешный прогноз или идемпотентный повтор
      422:
        description: Диагностический отказ (WARMUP, STALE, UNCLOSED, INVALID_OHLCV)
      503:
        description: Модель для запрошенного таймфрейма не загружена
    """
    start_time = time.perf_counter()
    trace_id = f"req-{uuid.uuid4().hex[:12]}"
    received_at_ms = int(time.time() * 1000)
    data = request.get_json(silent=True)

    tf = str((data.get("tf") or data.get("timeframe") or "1m") if isinstance(data, dict) else "1m").strip()
    engine = ENGINES.get(tf)
    if engine is None:
        return reject_response(
            trace_id,
            "MODEL_NOT_LOADED",
            f"No model loaded for timeframe {tf!r}. Loaded: {list(ENGINES.keys())}",
            symbol=data.get("symbol") if isinstance(data, dict) else None,
            tf=tf,
            http_status=422 if tf == "1D" else 503,
        )

    try:
        req = parse_predict_request(
            data,
            received_at_ms=received_at_ms,
            expected_lookback=engine.lookback_steps,
            expected_bar_ms=engine.bar_duration_ms,
        )
    except ValidationRejectError as err:
        sym = data.get("symbol") if isinstance(data, dict) else None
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

    idem_key = f"{req.symbol}:{req.tf}:{req.window_end_timestamp}" if req.window_end_timestamp is not None else None
    if idem_key is not None and Path(STATE_DB_PATH).exists():
        with closing(sqlite3.connect(STATE_DB_PATH)) as conn, conn:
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
        response_payload = engine.predict(req, mode=MODE)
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
        with closing(sqlite3.connect(STATE_DB_PATH)) as conn, conn:
            conn.execute(
                "INSERT OR IGNORE INTO processed_windows (idempotency_key, created_at, response_json) VALUES (?, ?, ?)",
                (idem_key, response_payload["generatedAt"], json.dumps(response_payload)),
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


def _process_batch(data: dict, received_at_ms: int, trace_id: str, start_time: float):
    try:
        tf, generated_at, lookback, items = parse_batch_payload(data, received_at_ms=received_at_ms)
    except ValidationRejectError as err:
        return reject_response(trace_id, err.code, err.message, http_status=err.http_status)

    engine = ENGINES.get(tf)
    if engine is None:
        return reject_response(
            trace_id,
            "MODEL_NOT_LOADED",
            f"No model loaded for timeframe {tf!r}. Loaded: {list(ENGINES.keys())}",
            tf=tf,
            http_status=422 if tf == "1D" else 503,
        )

    if lookback is not None and lookback != engine.lookback_steps:
        return reject_response(
            trace_id,
            "INVALID_LOOKBACK_STEPS",
            f"Для {tf} ожидалось lookbackSteps={engine.lookback_steps}, получено: {lookback}",
            tf=tf,
            http_status=422,
        )

    if not items:
        return jsonify(
            {
                "contract_version": "1.0.0",
                "source_contract_version": f"model-window-{engine.lookback_steps}x6-v1",
                "trace_id": trace_id,
                "status": "OK",
                "diagnostic_code": "EMPTY_ITEMS_BATCH",
                "mode": MODE,
                "timeframe": tf,
                "sourceGeneratedAt": generated_at,
                "receivedAtMs": received_at_ms,
                "generatedAt": datetime.now(timezone.utc).isoformat(),
                "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
                "model_version": engine.model_version,
                "feature_schema_version": engine.feature_schema_version,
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
                    "timeframe": tf,
                    "windowEndTimestamp": raw_ts,
                    "predicted_turn_event": None,
                    "event_probabilities": None,
                    "predicted_turn_state": None,
                    "state_probabilities": None,
                    "model_version": engine.model_version,
                    "feature_schema_version": engine.feature_schema_version,
                }
            )
            continue

        normalized_item = normalize_batch_item(item, tf)

        try:
            req = parse_predict_request(
                normalized_item,
                received_at_ms=received_at_ms,
                expected_lookback=engine.lookback_steps,
                expected_bar_ms=engine.bar_duration_ms,
            )
            pred = engine.predict(req, mode=MODE)
            results.append(pred)
        except ValidationRejectError as err:
            results.append(
                {
                    "status": "REJECTED",
                    "diagnostic_code": err.code,
                    "diagnostic_message": err.message,
                    "symbol": sym,
                    "timeframe": tf,
                    "windowEndTimestamp": raw_ts,
                    "predicted_turn_event": None,
                    "event_probabilities": None,
                    "predicted_turn_state": None,
                    "state_probabilities": None,
                    "model_version": engine.model_version,
                    "feature_schema_version": engine.feature_schema_version,
                }
            )

    return jsonify(
        {
            "contract_version": "1.0.0",
            "source_contract_version": f"model-window-{engine.lookback_steps}x6-v1",
            "trace_id": trace_id,
            "status": "OK",
            "diagnostic_code": None,
            "mode": MODE,
            "timeframe": tf,
            "sourceGeneratedAt": generated_at,
            "receivedAtMs": received_at_ms,
            "generatedAt": datetime.now(timezone.utc).isoformat(),
            "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
            "model_version": engine.model_version,
            "feature_schema_version": engine.feature_schema_version,
            "count": len(results),
            "results": results,
        }
    ), 200


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """Пакетный инференс по контракту MarketScreener model-window-64x6-v1
    ---
    parameters:
      - name: body
        in: body
        required: true
        schema:
          type: object
          properties:
            contractVersion:
              type: string
              example: "model-window-64x6-v1"
            timeframe:
              type: string
              example: "1m"
            lookbackSteps:
              type: integer
              example: 64
            featureColumns:
              type: array
              items:
                type: string
              example: ["rd_value", "open", "high", "low", "close", "volume"]
            generatedAt:
              type: string
              example: "2026-12-18T12:39:07.742Z"
            items:
              type: array
              items:
                type: object
    responses:
      200:
        description: Пакетный прогноз по списку инструментов (включая пустой items)
      422:
        description: Некорректный конверт батча
      503:
        description: Модели не загружены
    """

    start_time = time.perf_counter()
    trace_id = f"batch-{uuid.uuid4().hex[:12]}"
    received_at_ms = int(time.time() * 1000)
    data = request.get_json(silent=True)
    if not ENGINES:
        return reject_response(trace_id, "MODEL_NOT_LOADED", "Model engines are not initialized", http_status=503)
    return _process_batch(data, received_at_ms, trace_id, start_time)


@app.route("/predict/pull", methods=["POST"])
def predict_pull():
    """Забирает актуальное окно по Basic Auth из MS_SOURCE_API_URL и выполняет инференс
    ---
    parameters:
      - name: body
        in: body
        required: false
        schema:
          type: object
          properties:
            url:
              type: string
              description: "Опциональный override URL источника"
    responses:
      200:
        description: Успешный pull и пакетный инференс
      502:
        description: Ошибка внешнего источника или авторизации
      503:
        description: Модели не загружены
    """

    start_time = time.perf_counter()
    trace_id = f"pull-{uuid.uuid4().hex[:12]}"
    if not ENGINES:
        return reject_response(trace_id, "MODEL_NOT_LOADED", "Model engines are not initialized", http_status=503)
    body = request.get_json(silent=True) or {}
    override_url = body.get("url") if isinstance(body, dict) else None
    response_metadata = {}
    try:
        data, received_at_ms = fetch_live_window_batch(
            url=override_url,
            response_metadata=response_metadata,
        )
    except LiveSourceError as err:
        return reject_response(trace_id, err.code, err.message, http_status=err.http_status)

    log_dir = os.getenv("MS_LIVE_CAPTURE_DIR")
    if log_dir:
        try:
            capture_live_snapshot(
                data,
                received_at_ms,
                trace_id,
                ENGINES,
                log_dir,
                response_metadata,
            )
        except SnapshotWriteError:
            logger.error(
                "Live snapshot write failed; inference stopped",
                exc_info=True,
                extra={"extra_data": {"trace_id": trace_id}},
            )
            return reject_response(
                trace_id,
                "SNAPSHOT_WRITE_ERROR",
                "Не удалось сохранить обязательный live-снимок; inference остановлен",
                http_status=503,
            )

    return _process_batch(data, received_at_ms, trace_id, start_time)


def main() -> None:
    init_state_db()
    load_artifacts()
    host = os.getenv("MS_API_HOST", "0.0.0.0")
    port = int(os.getenv("MS_API_PORT", "8080"))
    app.run(host=host, port=port)


if __name__ == "__main__":
    main()
