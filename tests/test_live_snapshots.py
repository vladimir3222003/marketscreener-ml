from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from src.service import api as api_module
from src.service.snapshots import (
    SnapshotWriteError,
    capture_live_snapshot,
)

RECEIVED_AT_MS = 1793145600500
RECEIVED_AT_UTC = "2026-10-28T00:00:00.500Z"
WINDOW_END_TIMESTAMP = 1793145540000
SOURCE_GENERATED_AT = "2026-10-28T00:00:00.450Z"
SOURCE_URL = "https://marketscreener.test/live"
SOURCE_USERNAME = "pit-test-user"
SOURCE_PASSWORD = "pit-test-password"


def make_window(size: int = 64) -> list[list[float]]:
    rng = np.random.default_rng(42)
    closes = 100 + np.cumsum(rng.normal(0.0, 0.05, size=size))
    closes = np.maximum(closes, 1.0)
    rows = []
    for index in range(size):
        close = float(closes[index])
        open_ = float(closes[index - 1]) if index else close
        rows.append([
            -0.73231655 + index * 0.00000123,
            open_,
            max(open_, close) + 0.02,
            max(0.01, min(open_, close) - 0.02),
            close,
            1500.0 + index * 10.0,
        ])
    return rows


def make_payload(generated_at=SOURCE_GENERATED_AT) -> dict:
    payload = {
        "contractVersion": "model-window-64x6-v1",
        "timeframe": "1m",
        "lookbackSteps": 64,
        "featureColumns": ["rd_value", "open", "high", "low", "close", "volume"],
        "items": [{
            "status": "READY",
            "symbol": "1000PEPE",
            "windowEndTimestamp": WINDOW_END_TIMESTAMP,
            "schema_version": "1.1.0",
            "features": make_window(),
        }],
    }
    if generated_at is not None:
        payload["generatedAt"] = generated_at
    return payload


def canonical_hash(value) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def engine_stub() -> SimpleNamespace:
    return SimpleNamespace(
        lookback_steps=64,
        bar_duration_ms=60_000,
        feature_schema_version="1.1.0",
    )


class LiveSnapshotUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.capture_directory = Path(self._temporary_directory.name)

    def tearDown(self) -> None:
        self._temporary_directory.cleanup()

    def capture(self, payload: dict, trace_id: str = "pull-test") -> Path:
        return capture_live_snapshot(
            payload,
            RECEIVED_AT_MS,
            trace_id,
            {"1m": engine_stub()},
            self.capture_directory,
        )

    def test_raw_values_time_and_absent_metadata_are_preserved(self) -> None:
        payload = make_payload(generated_at=None)
        path = self.capture(payload)
        snapshot = json.loads(path.read_text(encoding="utf-8"))
        window = payload["items"][0]["features"]
        record = snapshot["windows"][0]

        self.assertEqual(snapshot["snapshot_schema_version"], "1.0.0")
        self.assertEqual(snapshot["received_at_ms"], RECEIVED_AT_MS)
        self.assertEqual(snapshot["received_at_utc"], RECEIVED_AT_UTC)
        self.assertIsNone(snapshot["source_generated_at"])
        self.assertEqual(snapshot["raw_payload"], payload)
        self.assertEqual(snapshot["raw_response_sha256"], canonical_hash(payload))
        self.assertEqual(snapshot["raw_response_hash_basis"], "canonical-json-payload")
        self.assertIsNone(snapshot["raw_response_body"])
        self.assertEqual(record["rd_values"], [row[0] for row in window])
        self.assertEqual(record["ohlcv"], [row[1:] for row in window])
        self.assertEqual(record["symbol"], "1000PEPE")
        self.assertEqual(record["timeframe"], "1m")
        self.assertEqual(record["window_end_timestamp"], WINDOW_END_TIMESTAMP)
        self.assertIsNone(record["source_generated_at"])
        self.assertIsNone(record["bar_timestamps"])
        self.assertEqual(record["feature_columns"], payload["featureColumns"])
        self.assertEqual(
            record["normalized_window_sha256"],
            canonical_hash(np.asarray(window, dtype=np.float64).tolist()),
        )

    def test_repeated_window_creates_a_new_immutable_record(self) -> None:
        payload = make_payload()
        first_path = self.capture(payload)
        first_bytes = first_path.read_bytes()
        first = json.loads(first_bytes)
        second_path = self.capture(payload)
        second = json.loads(second_path.read_text(encoding="utf-8"))

        self.assertNotEqual(first_path, second_path)
        self.assertNotEqual(first["snapshot_id"], second["snapshot_id"])
        self.assertNotEqual(
            first["windows"][0]["snapshot_id"],
            second["windows"][0]["snapshot_id"],
        )
        self.assertEqual(first_path.read_bytes(), first_bytes)
        self.assertEqual(first["raw_response_sha256"], second["raw_response_sha256"])
        self.assertEqual(
            first["windows"][0]["normalized_window_sha256"],
            second["windows"][0]["normalized_window_sha256"],
        )
        first_key = first["windows"][0]
        second_key = second["windows"][0]
        self.assertEqual(
            (first_key["symbol"], first_key["timeframe"], first_key["window_end_timestamp"]),
            (second_key["symbol"], second_key["timeframe"], second_key["window_end_timestamp"]),
        )

    def test_filename_collision_never_overwrites_the_old_snapshot(self) -> None:
        payload = make_payload()
        with mock.patch("src.service.snapshots.uuid.uuid4") as uuid4:
            uuid4.return_value.hex = "fixed-snapshot-id"
            first_path = self.capture(payload)
            first_bytes = first_path.read_bytes()
            with self.assertRaises(SnapshotWriteError):
                self.capture(payload)
        self.assertEqual(first_path.read_bytes(), first_bytes)


class MockHttpResponse:
    def __init__(self, payload: dict):
        self.body = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return None

    def read(self) -> bytes:
        return self.body


class LiveSnapshotApiTests(unittest.TestCase):
    def setUp(self) -> None:
        manifest_path = Path("manifests/model_1m_manifest.json")
        if not manifest_path.is_file():
            self.skipTest("Модель ещё не обучена")
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.capture_directory = Path(self._temporary_directory.name) / "captures"
        self._original_db = api_module.STATE_DB_PATH
        api_module.STATE_DB_PATH = str(Path(self._temporary_directory.name) / "state.sqlite")
        api_module.load_artifacts(manifest_path)
        api_module.app.config["TESTING"] = True
        self.client = api_module.app.test_client()

    def tearDown(self) -> None:
        api_module.STATE_DB_PATH = self._original_db
        api_module.ENGINES.clear()
        api_module.LOADED_MODELS.clear()
        self._temporary_directory.cleanup()

    def post(self, payload: dict, capture: bool = True):
        environment = {
            "MS_SOURCE_API_URL": SOURCE_URL,
            "MS_SOURCE_USERNAME": SOURCE_USERNAME,
            "MS_SOURCE_PASSWORD": SOURCE_PASSWORD,
        }
        if capture:
            environment["MS_LIVE_CAPTURE_DIR"] = str(self.capture_directory)
        with mock.patch.dict(os.environ, environment, clear=True):
            with mock.patch(
                "urllib.request.urlopen",
                return_value=MockHttpResponse(payload),
            ) as urlopen:
                with mock.patch(
                    "src.service.live_client.time.time",
                    return_value=RECEIVED_AT_MS / 1000,
                ):
                    response = self.client.post("/predict/pull")
        return response, urlopen

    def snapshots(self) -> list[Path]:
        return sorted(self.capture_directory.glob("snapshot_*.json"))

    def test_snapshot_matches_model_input_and_excludes_authorization(self) -> None:
        payload = make_payload()
        engine = api_module.ENGINES["1m"]
        with mock.patch.object(engine, "predict", wraps=engine.predict) as predict:
            response, urlopen = self.post(payload)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["results"][0]["status"], "OK")
        paths = self.snapshots()
        self.assertEqual(len(paths), 1)
        snapshot = json.loads(paths[0].read_text(encoding="utf-8"))
        record = snapshot["windows"][0]
        expected_body = json.dumps(payload).encode("utf-8")
        self.assertEqual(snapshot["raw_response_hash_basis"], "http-response-body-bytes")
        self.assertEqual(snapshot["raw_response_body"], expected_body.decode("utf-8"))
        self.assertEqual(snapshot["raw_response_sha256"], hashlib.sha256(expected_body).hexdigest())
        self.assertEqual(snapshot["raw_payload"], payload)
        request = predict.call_args.args[0]
        self.assertEqual(record["normalized_window_sha256"], canonical_hash(request.window.tolist()))
        self.assertEqual(snapshot["source_generated_at"], SOURCE_GENERATED_AT)
        self.assertEqual(record["source_generated_at"], SOURCE_GENERATED_AT)

        http_request = urlopen.call_args.args[0]
        authorization = http_request.get_header("Authorization")
        self.assertTrue(authorization.startswith("Basic "))
        serialized = paths[0].read_text(encoding="utf-8")
        self.assertNotIn(SOURCE_USERNAME, serialized)
        self.assertNotIn(SOURCE_PASSWORD, serialized)
        self.assertNotIn(authorization, serialized)
        self.assertNotIn("Authorization", serialized)

    def test_enabling_capture_does_not_change_prediction(self) -> None:
        payload = make_payload()
        engine = api_module.ENGINES["1m"]
        engine.reset_state()
        without_capture, _ = self.post(payload, capture=False)
        expected = without_capture.get_json()["results"][0]

        engine.reset_state()
        with_capture, _ = self.post(payload, capture=True)
        actual = with_capture.get_json()["results"][0]

        self.assertEqual(without_capture.status_code, 200)
        self.assertEqual(with_capture.status_code, 200)
        self.assertEqual(actual["result"], expected["result"])
        self.assertEqual(actual["predicted_turn_state"], expected["predicted_turn_state"])
        self.assertEqual(actual["state_probabilities"], expected["state_probabilities"])
        self.assertEqual(len(self.snapshots()), 1)

    def test_snapshot_is_written_before_inference_validation_error(self) -> None:
        payload = make_payload()
        payload["items"][0]["schema_version"] = "incompatible-version"
        response, _ = self.post(payload)

        self.assertEqual(response.status_code, 200)
        result = response.get_json()["results"][0]
        self.assertEqual(result["status"], "REJECTED")
        self.assertEqual(result["diagnostic_code"], "SCHEMA_VERSION_MISMATCH")
        paths = self.snapshots()
        self.assertEqual(len(paths), 1)
        snapshot = json.loads(paths[0].read_text(encoding="utf-8"))
        self.assertIsNotNone(snapshot["windows"][0]["normalized_window_sha256"])

    def test_write_failure_is_visible_and_stops_inference(self) -> None:
        payload = make_payload()
        engine = api_module.ENGINES["1m"]
        with mock.patch.object(engine, "predict", wraps=engine.predict) as predict:
            with mock.patch("src.service.snapshots.os.link", side_effect=OSError("disk full")):
                response, _ = self.post(payload)

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.get_json()["diagnostic_code"], "SNAPSHOT_WRITE_ERROR")
        predict.assert_not_called()
        self.assertEqual(self.snapshots(), [])
        self.assertEqual(list(self.capture_directory.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
