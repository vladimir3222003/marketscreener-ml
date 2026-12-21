from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "live_capture" / "pull_once.ps1"
POWERSHELL = shutil.which("powershell.exe") if os.name == "nt" else None
SENSITIVE_MARKER = "mock-sensitive-value-must-not-be-logged"


class MockHandler(BaseHTTPRequestHandler):
    def send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self) -> None:
        self.server.requests.append({"method": "GET", "path": self.path})
        if self.path == "/health":
            self.send_json(200, {"status": "UP"})
        elif self.path == "/ready":
            status = self.server.ready_status
            payload = {"status": "READY" if status == 200 else "NOT_READY"}
            self.send_json(status, payload)
        else:
            self.send_json(404, {"status": "NOT_FOUND"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        self.server.requests.append({
            "method": "POST",
            "path": self.path,
            "body": body,
            "content_type": self.headers.get("Content-Type"),
            "authorization": self.headers.get("Authorization"),
        })
        self.server.pull_started.set()
        if self.server.block_pull:
            self.server.release_pull.wait(timeout=10)
        if self.server.pull_delay:
            time.sleep(self.server.pull_delay)

        status = self.server.pull_status
        if status == 200:
            payload = {
                "status": "OK",
                "diagnostic_code": None,
                "count": 0,
                "results": [],
                "trace_id": "mock-trace",
                "sensitive": SENSITIVE_MARKER,
            }
        else:
            payload = {
                "status": "REJECTED",
                "diagnostic_code": "MOCK_ERROR",
                "sensitive": SENSITIVE_MARKER,
            }
        self.send_json(status, payload)

    def log_message(self, format: str, *args) -> None:
        pass


@unittest.skipUnless(POWERSHELL, "Для проверки скрипта нужен Windows PowerShell")
class LiveCaptureScriptTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        self.server.daemon_threads = True
        self.server.requests = []
        self.server.ready_status = 200
        self.server.pull_status = 200
        self.server.pull_delay = 0
        self.server.block_pull = False
        self.server.pull_started = threading.Event()
        self.server.release_pull = threading.Event()
        self.server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.server_thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self) -> None:
        self.server.release_pull.set()
        self.server.shutdown()
        self.server.server_close()
        self.server_thread.join(timeout=5)
        self.temporary_directory.cleanup()

    def command(self, log_name: str, api_url: str | None = None, dry_run: bool = False) -> list[str]:
        arguments = [
            POWERSHELL,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(SCRIPT_PATH),
            "-ApiBaseUrl",
            api_url or self.base_url,
            "-DelaySeconds",
            "0",
            "-HealthTimeoutSeconds",
            "1",
            "-PullTimeoutSeconds",
            "1",
            "-LogPath",
            str(Path(self.temporary_directory.name) / log_name),
        ]
        if dry_run:
            arguments.append("-DryRun")
        return arguments

    def run_script(self, log_name: str = "run.log", api_url: str | None = None, dry_run: bool = False):
        return subprocess.run(
            self.command(log_name, api_url, dry_run),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )

    def log_text(self, log_name: str = "run.log") -> str:
        path = Path(self.temporary_directory.name) / log_name
        return path.read_text(encoding="utf-8-sig")

    def assert_exit_code(self, result, expected: int) -> None:
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)

    def test_success_uses_exact_contract_and_safe_log(self) -> None:
        result = self.run_script()

        self.assert_exit_code(result, 0)
        self.assertEqual([item["method"] for item in self.server.requests], ["GET", "GET", "POST"])
        pull = self.server.requests[-1]
        self.assertEqual(pull["path"], "/predict/pull")
        self.assertEqual(json.loads(pull["body"]), {})
        self.assertEqual(pull["content_type"], "application/json")
        self.assertIsNone(pull["authorization"])
        log = self.log_text()
        self.assertIn("SUCCESS http=200 status=OK", log)
        self.assertIn("trace_id=mock-trace", log)
        self.assertNotIn(SENSITIVE_MARKER, log)

    def test_dry_run_checks_readiness_without_post(self) -> None:
        result = self.run_script(dry_run=True)

        self.assert_exit_code(result, 0)
        self.assertEqual([item["path"] for item in self.server.requests], ["/health", "/ready"])
        self.assertIn("DRY_RUN_OK health=UP ready=READY pull_sent=no", self.log_text())

    def test_unavailable_api_returns_error(self) -> None:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            unused_url = f"http://127.0.0.1:{sock.getsockname()[1]}"

        result = self.run_script(api_url=unused_url)

        self.assert_exit_code(result, 1)
        self.assertIn("FAILED stage=health", self.log_text())

    def test_http_500_and_503_return_errors(self) -> None:
        for status in (500, 503):
            with self.subTest(status=status):
                self.server.pull_status = status
                log_name = f"error-{status}.log"
                result = self.run_script(log_name=log_name)

                self.assert_exit_code(result, 1)
                log = self.log_text(log_name)
                self.assertIn(f"FAILED stage=pull http={status}", log)
                self.assertNotIn(SENSITIVE_MARKER, log)

    def test_timeout_returns_error(self) -> None:
        self.server.pull_delay = 3

        result = self.run_script()

        self.assert_exit_code(result, 1)
        self.assertIn("FAILED stage=pull web_status=Timeout", self.log_text())

    def test_not_ready_api_stops_before_pull(self) -> None:
        self.server.ready_status = 503

        result = self.run_script()

        self.assert_exit_code(result, 1)
        self.assertIn("FAILED stage=ready http=503", self.log_text())
        self.assertFalse(any(item["method"] == "POST" for item in self.server.requests))

    def test_parallel_invocation_is_skipped(self) -> None:
        self.server.block_pull = True
        first = subprocess.Popen(
            self.command("first.log"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            self.assertTrue(self.server.pull_started.wait(timeout=10))
            second = self.run_script(log_name="second.log")

            self.assert_exit_code(second, 0)
            self.assertIn("SKIPPED reason=already_running", self.log_text("second.log"))
            pulls = [item for item in self.server.requests if item["method"] == "POST"]
            self.assertEqual(len(pulls), 1)
        finally:
            self.server.release_pull.set()
            stdout, stderr = first.communicate(timeout=10)
        self.assertEqual(first.returncode, 0, stdout + stderr)

    def test_powershell_syntax(self) -> None:
        command = (
            "$tokens=$null; $errors=$null; "
            f"[System.Management.Automation.Language.Parser]::ParseFile('{SCRIPT_PATH}', "
            "[ref]$tokens, [ref]$errors) | Out-Null; "
            "if ($errors.Count) { $errors | ForEach-Object { Write-Error $_.Message }; exit 1 }"
        )
        result = subprocess.run(
            [POWERSHELL, "-NoProfile", "-Command", command],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )

        self.assert_exit_code(result, 0)


if __name__ == "__main__":
    unittest.main()
