from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from src.service.schemas import (
    INPUT_COLUMNS,
    ValidationRejectError,
    normalize_batch_item,
    parse_batch_payload,
    parse_predict_request,
)

SNAPSHOT_SCHEMA_VERSION = "1.0.0"


class SnapshotWriteError(RuntimeError):
    pass


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _received_at_utc(received_at_ms: int) -> str:
    seconds, milliseconds = divmod(received_at_ms, 1000)
    value = datetime.fromtimestamp(seconds, tz=timezone.utc).replace(
        microsecond=milliseconds * 1000
    )
    return value.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _validation_error(error: ValidationRejectError) -> dict[str, str]:
    return {"code": error.code, "message": error.message}


def _raw_values(raw_window: Any) -> tuple[list[Any] | None, list[Any] | None]:
    if not isinstance(raw_window, list):
        return None, None
    rd_values = []
    ohlcv = []
    for row in raw_window:
        if isinstance(row, (list, tuple)) and len(row) == len(INPUT_COLUMNS):
            rd_values.append(row[0])
            ohlcv.append(list(row[1:]))
        else:
            rd_values.append(None)
            ohlcv.append(None)
    return rd_values, ohlcv


def build_live_snapshot(
    payload: dict[str, Any],
    received_at_ms: int,
    engines: Mapping[str, Any],
    response_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    snapshot_id = uuid.uuid4().hex
    received_at_utc = _received_at_utc(received_at_ms)
    raw_body = response_metadata.get("body_bytes") if response_metadata is not None else None
    if isinstance(raw_body, bytes):
        raw_response_sha256 = hashlib.sha256(raw_body).hexdigest()
        raw_response_body = raw_body.decode("utf-8")
        raw_response_hash_basis = "http-response-body-bytes"
    else:
        raw_response_sha256 = _sha256(payload)
        raw_response_body = None
        raw_response_hash_basis = "canonical-json-payload"
    snapshot = {
        "snapshot_schema_version": SNAPSHOT_SCHEMA_VERSION,
        "snapshot_id": snapshot_id,
        "received_at_ms": received_at_ms,
        "received_at_utc": received_at_utc,
        "source_generated_at": None,
        "timeframe": None,
        "feature_columns": list(INPUT_COLUMNS),
        "raw_response_sha256": raw_response_sha256,
        "raw_response_hash_basis": raw_response_hash_basis,
        "raw_response_body": raw_response_body,
        "raw_payload": payload,
        "windows": [],
    }

    try:
        timeframe, generated_at, lookback, items = parse_batch_payload(
            payload,
            received_at_ms=received_at_ms,
        )
    except ValidationRejectError as error:
        snapshot["envelope_validation_error"] = _validation_error(error)
        return snapshot
    except (TypeError, ValueError) as error:
        snapshot["envelope_validation_error"] = {
            "code": "INVALID_BATCH_PAYLOAD",
            "message": str(error),
        }
        return snapshot

    snapshot["source_generated_at"] = generated_at
    snapshot["timeframe"] = timeframe
    engine = engines.get(timeframe)
    batch_error = None
    if engine is None:
        batch_error = {
            "code": "MODEL_NOT_LOADED",
            "message": f"No model loaded for timeframe {timeframe!r}",
        }
    elif lookback is not None and lookback != engine.lookback_steps:
        batch_error = {
            "code": "INVALID_LOOKBACK_STEPS",
            "message": (
                f"Expected lookbackSteps={engine.lookback_steps}, "
                f"received {lookback}"
            ),
        }

    for index, item in enumerate(items):
        normalized_item = normalize_batch_item(item, timeframe)
        raw_window = normalized_item["window"]
        rd_values, ohlcv = _raw_values(raw_window)
        item_status = (
            str(item.get("status") or "").upper()
            if isinstance(item, dict)
            else ""
        )
        record = {
            "snapshot_id": f"{snapshot_id}:{index}",
            "item_index": index,
            "received_at_ms": received_at_ms,
            "received_at_utc": received_at_utc,
            "source_generated_at": generated_at,
            "symbol": normalized_item["symbol"],
            "timeframe": timeframe,
            "window_end_timestamp": normalized_item["windowEndTimestamp"],
            "bar_timestamps": None,
            "feature_columns": list(INPUT_COLUMNS),
            "source_status": item_status or None,
            "rd_values": rd_values,
            "ohlcv": ohlcv,
            "raw_response_sha256": snapshot["raw_response_sha256"],
            "normalized_window_sha256": None,
            "model_feature_schema_version": (
                engine.feature_schema_version if engine is not None else None
            ),
            "validation_error": batch_error,
        }

        if record["validation_error"] is None and item_status == "WARMUP":
            record["validation_error"] = {
                "code": "SOURCE_WARMUP",
                "message": "Source window is in warmup",
            }

        if record["validation_error"] is None:
            try:
                request = parse_predict_request(
                    normalized_item,
                    received_at_ms=received_at_ms,
                    expected_lookback=engine.lookback_steps,
                    expected_bar_ms=engine.bar_duration_ms,
                )
            except ValidationRejectError as error:
                record["validation_error"] = _validation_error(error)
            else:
                normalized_window = request.window.tolist()
                record["symbol"] = request.symbol
                record["window_end_timestamp"] = request.window_end_timestamp
                record["normalized_window_sha256"] = _sha256(normalized_window)

        snapshot["windows"].append(record)

    return snapshot


def _write_json_atomic(path: Path, document: dict[str, Any]) -> None:
    temporary_path = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(document, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_path, path)
        if os.name != "nt":
            directory_descriptor = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_descriptor)
            finally:
                os.close(directory_descriptor)
    except FileExistsError as error:
        raise SnapshotWriteError(f"Snapshot already exists: {path}") from error
    except (OSError, TypeError, ValueError) as error:
        raise SnapshotWriteError("Unable to persist live snapshot") from error
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass


def capture_live_snapshot(
    payload: dict[str, Any],
    received_at_ms: int,
    trace_id: str,
    engines: Mapping[str, Any],
    directory: str | Path,
    response_metadata: Mapping[str, Any] | None = None,
) -> Path:
    try:
        snapshot = build_live_snapshot(payload, received_at_ms, engines, response_metadata)
    except (TypeError, ValueError) as error:
        raise SnapshotWriteError("Unable to build live snapshot") from error
    path = (
        Path(directory)
        / f"snapshot_{received_at_ms}_{trace_id}_{snapshot['snapshot_id']}.json"
    )
    _write_json_atomic(path, snapshot)
    return path
