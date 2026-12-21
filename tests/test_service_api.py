from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from src.service import api as api_module


def _make_valid_window(n: int = 64, base_price: float = 100.0) -> list[list[float]]:
    rng = np.random.default_rng(42)
    closes = base_price + np.cumsum(rng.normal(0.0, 0.05, size=n))
    closes = np.maximum(closes, 1.0)
    rows = []
    for i in range(n):
        c = float(closes[i])
        o = float(closes[i - 1]) if i > 0 else c
        h = max(o, c) + 0.02
        low = max(0.01, min(o, c) - 0.02)
        rd = float(0.1 * i)
        vol = 1500.0 + i * 10.0
        rows.append([rd, o, h, low, c, vol])
    return rows


class ServiceApiIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        manifest_path = Path("manifests/model_1m_manifest.json")
        if not manifest_path.is_file():
            self.skipTest("Модель ещё не обучена (отсутствует manifests/model_1m_manifest.json)")

        self._tmp_dir = tempfile.TemporaryDirectory()
        self._orig_db = api_module.STATE_DB_PATH
        self._orig_manifest = api_module.MANIFEST_PATH

        api_module.STATE_DB_PATH = str(Path(self._tmp_dir.name) / "idempotency.sqlite")
        api_module.MANIFEST_PATH = str(manifest_path)
        api_module.init_state_db()
        api_module.load_artifacts(manifest_path)
        api_module.app.config["TESTING"] = True
        self.client = api_module.app.test_client()

    def tearDown(self) -> None:
        api_module.STATE_DB_PATH = self._orig_db
        api_module.MANIFEST_PATH = self._orig_manifest
        self._tmp_dir.cleanup()

    def test_health_and_ready(self) -> None:
        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.get_json()["status"], "UP")

        r_ready = self.client.get("/ready")
        self.assertEqual(r_ready.status_code, 200)
        body = r_ready.get_json()
        self.assertEqual(body["status"], "READY")
        self.assertIn("1m", body["loaded_timeframes"])

    def test_predict_ready_and_idempotency(self) -> None:
        now_ms = int(time.time() * 1000)
        window_end_ts = ((now_ms - 120_000) // 60_000) * 60_000
        payload = {
            "symbol": "1000PEPE",
            "tf": "1m",
            "windowEndTimestamp": window_end_ts,
            "schema_version": api_module.ENGINES["1m"].feature_schema_version,
            "window": _make_valid_window(64),
        }

        r1 = self.client.post("/predict", json=payload)
        self.assertEqual(r1.status_code, 200)
        data1 = r1.get_json()
        self.assertEqual(data1["status"], "OK")
        self.assertEqual(data1["symbol"], "1000PEPE")
        self.assertIn(data1["predicted_turn_state"], {"SELL_HOLD", "NEUTRAL", "BUY_HOLD"})
        self.assertEqual(set(data1["state_probabilities"].keys()), {"SELL_HOLD", "NEUTRAL", "BUY_HOLD"})
        self.assertAlmostEqual(sum(data1["state_probabilities"].values()), 1.0, places=4)

        r2 = self.client.post("/predict", json=payload)
        self.assertEqual(r2.status_code, 200)
        data2 = r2.get_json()
        self.assertEqual(data2["diagnostic_code"], "DUPLICATE_WINDOW_IDEMPOTENT_REPLAY")
        self.assertEqual(data2["predicted_turn_state"], data1["predicted_turn_state"])

    def test_predict_rejects_warmup_stale_unclosed_and_invalid(self) -> None:
        now_ms = int(time.time() * 1000)
        valid_ts = ((now_ms - 120_000) // 60_000) * 60_000

        # 1. WARMUP (< 64 баров)
        r_warmup = self.client.post("/predict", json={
            "symbol": "BTCUSDT", "tf": "1m", "windowEndTimestamp": valid_ts,
            "window": _make_valid_window(32),
        })
        self.assertEqual(r_warmup.status_code, 422)
        self.assertEqual(r_warmup.get_json()["diagnostic_code"], "WARMUP_OR_INCOMPLETE_WINDOW")
        self.assertIsNone(r_warmup.get_json()["predicted_turn_state"])

        # 2. STALE (> 15 минут)
        stale_ts = now_ms - 20 * 60_000
        r_stale = self.client.post("/predict", json={
            "symbol": "BTCUSDT", "tf": "1m", "windowEndTimestamp": stale_ts,
            "window": _make_valid_window(64),
        })
        self.assertEqual(r_stale.status_code, 422)
        self.assertEqual(r_stale.get_json()["diagnostic_code"], "STALE_WINDOW")

        # 3. UNCLOSED BAR
        unclosed_ts = now_ms - 10_000
        r_unclosed = self.client.post("/predict", json={
            "symbol": "BTCUSDT", "tf": "1m", "windowEndTimestamp": unclosed_ts,
            "window": _make_valid_window(64),
        })
        self.assertEqual(r_unclosed.status_code, 422)
        self.assertEqual(r_unclosed.get_json()["diagnostic_code"], "UNCLOSED_CANDLE")

        # 4. INVALID OHLCV
        bad_win = _make_valid_window(64)
        bad_win[-1][2] = 50.0
        bad_win[-1][3] = 150.0
        r_invalid = self.client.post("/predict", json={
            "symbol": "BTCUSDT", "tf": "1m", "windowEndTimestamp": valid_ts,
            "window": bad_win,
        })
        self.assertEqual(r_invalid.status_code, 422)
        self.assertEqual(r_invalid.get_json()["diagnostic_code"], "INVALID_OHLCV")


if __name__ == "__main__":
    unittest.main()
