from __future__ import annotations

import os
import time
import urllib.error
import urllib.request
import base64
import json
from typing import Any


class LiveSourceError(RuntimeError):
    """Ошибка обращения к внешнему источнику данных MarketScreener."""

    def __init__(self, code: str, message: str, http_status: int = 502):
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status


def fetch_live_window_batch(
    url: str | None = None,
    username: str | None = None,
    password: str | None = None,
    timeout_sec: float = 10.0,
    response_metadata: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], int]:
    """Запрашивает текущий батч окон [64][6] у внешнего API с Basic Auth.

    Возвращает (payload_dict, received_at_ms).
    Учётные данные берутся только из аргументов или ENV (MS_SOURCE_*).
    В response_metadata можно передать словарь для исходного HTTP-body.
    """
    target_url = (url or os.getenv("MS_SOURCE_API_URL") or "").strip()
    user = (username or os.getenv("MS_SOURCE_USERNAME") or "").strip()
    pwd = (password or os.getenv("MS_SOURCE_PASSWORD") or "").strip()

    if not target_url:
        raise LiveSourceError("SOURCE_URL_NOT_CONFIGURED", "Не задан MS_SOURCE_API_URL", 500)
    if not user or not pwd:
        raise LiveSourceError("SOURCE_CREDENTIALS_MISSING", "Не заданы MS_SOURCE_USERNAME / MS_SOURCE_PASSWORD", 500)

    token = base64.b64encode(f"{user}:{pwd}".encode("utf-8")).decode("ascii")
    req = urllib.request.Request(
        target_url,
        method="GET",
        headers={
            "Authorization": f"Basic {token}",
            "Accept": "application/json",
            "User-Agent": "marketscreener-ml-client/1.0",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw_bytes = resp.read()
            received_at_ms = int(time.time() * 1000)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise LiveSourceError("SOURCE_AUTH_FAILED", f"Ошибка авторизации источника (HTTP {exc.code})", 502) from exc
        raise LiveSourceError("SOURCE_HTTP_ERROR", f"Источник вернул HTTP {exc.code}", 502) from exc
    except urllib.error.URLError as exc:
        raise LiveSourceError("SOURCE_UNREACHABLE", f"Источник недоступен: {exc.reason}", 502) from exc

    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LiveSourceError("SOURCE_INVALID_JSON", "Источник вернул некорректный JSON", 502) from exc

    if response_metadata is not None:
        response_metadata["body_bytes"] = raw_bytes

    return payload, received_at_ms
