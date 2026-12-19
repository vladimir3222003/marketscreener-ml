from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features.feature_builder import INPUT, _calculate, get_schema_version
from src.models.contract import CLASS_NAMES
from src.models.smoothing import SmootherState, step
from src.models.tabular import DirectionModel
from src.service.schemas import MINUTE_MS, PredictRequest, ValidationRejectError

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TF_DEFAULT_BAR_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1D": 86_400_000,
}

class DirectionInferenceEngine:
    """Каузальный движок online-инференса для direction-state (мультитаймфрейм)."""

    def __init__(
        self,
        model: DirectionModel,
        model_version: str,
        feature_schema_version: str,
        include_rd: bool,
        timeframe: str = "1m",
        bar_duration_ms: int = MINUTE_MS,
        lookback_steps: int = 64,
    ):
        self.model = model
        self.model_version = model_version
        self.feature_schema_version = feature_schema_version
        self.include_rd = include_rd
        self.timeframe = timeframe
        self.bar_duration_ms = int(bar_duration_ms)
        self.lookback_steps = int(lookback_steps)
        self._smoother_states: dict[str, SmootherState] = {}

    @classmethod
    def from_manifest(cls, manifest_path: str | Path) -> "DirectionInferenceEngine":
        m_path = Path(manifest_path)
        if not m_path.is_absolute():
            m_path = PROJECT_ROOT / m_path
        if not m_path.is_file():
            raise FileNotFoundError(f"Манифест модели не найден: {m_path}")

        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        tf = str(manifest.get("timeframe", "1m"))
        bar_ms = int(manifest.get("bar_duration_ms") or TF_DEFAULT_BAR_MS.get(tf, MINUTE_MS))
        lookback = int(manifest.get("lookback_steps") or 64)

        artifact_rel = manifest["artifact"]["path"]
        artifact_path = Path(artifact_rel)
        if not artifact_path.is_absolute():
            artifact_path = PROJECT_ROOT / artifact_path

        expected_sha = manifest["artifact"].get("sha256")
        feature_names = manifest["feature_names"]
        include_rd = bool(manifest.get("include_rd", any(f.startswith("rd_") for f in feature_names)))

        schema_info = manifest.get("feature_schema") or {}
        schema_ver = schema_info.get("version") or get_schema_version(include_rd=include_rd)

        model = DirectionModel.load(
            artifact_path,
            expected_sha256=expected_sha,
            expected_feature_names=feature_names,
        )
        return cls(
            model=model,
            model_version=manifest.get("model_version", f"direction-{tf}-v1"),
            feature_schema_version=str(schema_ver),
            include_rd=include_rd,
            timeframe=tf,
            bar_duration_ms=bar_ms,
            lookback_steps=lookback,
        )

    def reset_state(self, symbol: str | None = None) -> None:
        if symbol is None:
            self._smoother_states.clear()
        else:
            self._smoother_states.pop(symbol, None)

    def predict(self, req: PredictRequest, mode: str = "DRY_RUN") -> dict[str, Any]:
        if req.schema_version is not None and req.schema_version != self.feature_schema_version:
            raise ValidationRejectError(
                "SCHEMA_VERSION_MISMATCH",
                f"Ожидалась схема {self.feature_schema_version}, получена {req.schema_version}",
            )

        df_win = pd.DataFrame(req.window, columns=INPUT)
        features_df = _calculate(
            df_win,
            include_rd=self.include_rd,
            lookback_steps=self.lookback_steps,
        ).tail(1)
        if not np.isfinite(features_df.to_numpy()).all():
            raise ValidationRejectError("FEATURE_CALCULATION_ERROR", "Неконечные значения признаков")

        proba = self.model.predict_proba(features_df)[0]
        if not np.isfinite(proba).all():
            raise ValidationRejectError("MODEL_OUTPUT_NAN", "Модель вернула некорректные вероятности")

        raw_code = int((-1, 0, 1)[int(np.argmax(proba))])

        # Каузальное сглаживание с проверкой непрерывности шага именно для текущего ТФ (bar_duration_ms)
        prev_mem = self._smoother_states.get(req.symbol, SmootherState())
        ts_for_smoother = req.window_end_timestamp if req.window_end_timestamp is not None else req.received_at_ms
        if prev_mem.last_timestamp is not None and (ts_for_smoother - prev_mem.last_timestamp) != self.bar_duration_ms:
            prev_mem = SmootherState()

        # Передаём synthetic 60_000 шаг внутрь step(), так как gap уже проверен выше по self.bar_duration_ms
        mem_for_step = SmootherState(
            state=prev_mem.state,
            candidate=prev_mem.candidate,
            count=prev_mem.count,
            last_timestamp=(ts_for_smoother - MINUTE_MS) if prev_mem.last_timestamp is not None else None,
        )
        new_mem, smoothed_code, low_conf = step(mem_for_step, proba, ts_for_smoother, self.model.smoothing)
        self._smoother_states[req.symbol] = new_mem

        state_label = CLASS_NAMES[int(smoothed_code)]
        state_probs = {
            "SELL_HOLD": round(float(proba[0]), 6),
            "NEUTRAL": round(float(proba[1]), 6),
            "BUY_HOLD": round(float(proba[2]), 6),
        }
        now_iso = datetime.now(timezone.utc).isoformat()

        return {
            "contract_version": "1.0.0",
            "status": "OK",
            "diagnostic_code": None,
            "mode": mode,
            "symbol": req.symbol,
            "timeframe": self.timeframe,
            "windowEndTimestamp": req.window_end_timestamp,
            "generatedAt": now_iso,
            "predicted_turn_event": None,
            "event_probabilities": None,
            "predicted_turn_state": state_label,
            "state_probabilities": state_probs,
            "model_version": self.model_version,
            "feature_schema_version": self.feature_schema_version,
            "result": {
                "prediction_code": int(smoothed_code),
                "prediction_label": state_label,
                "raw_prediction_code": raw_code,
                "raw_prediction_label": CLASS_NAMES[raw_code],
                "low_confidence": bool(low_conf),
                "confidence": round(float(np.max(proba)), 6),
                "probabilities": state_probs,
            },
        }
