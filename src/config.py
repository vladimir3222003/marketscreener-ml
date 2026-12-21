from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = PROJECT_ROOT / "configs"


class ConfigError(ValueError):
    """Ошибка загрузки или валидации YAML-конфигурации."""


def load_yaml(config_path: str | Path) -> dict[str, Any]:
    """Загружает YAML-файл и гарантирует, что корень является словарём."""
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Файл конфигурации не найден: {path}")

    with path.open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)

    if data is None:
        raise ConfigError(f"Файл конфигурации пуст: {path}")
    if not isinstance(data, dict):
        raise ConfigError(f"Ожидался словарь в корне конфигурации: {path}")
    return data


def resolve_path(relative_or_abs: str | Path, base_dir: Path = PROJECT_ROOT) -> Path:
    """Преобразует путь из конфига в абсолютный Path относительно корня проекта."""
    path = Path(relative_or_abs)
    return path if path.is_absolute() else (base_dir / path)


def load_data_contract(config_path: str | Path = "configs/data.yaml") -> dict[str, Any]:
    """Загружает и проверяет базовый контракт данных (configs/data.yaml)."""
    cfg = load_yaml(config_path)

    schema = cfg.get("schema", {})
    rules = cfg.get("rules", {})
    paths = cfg.get("paths", {})

    forbidden = set(schema.get("forbidden_ml_columns", []))
    unassigned = set(schema.get("unassigned_optional_columns", []))
    feature_cols = list(schema.get("feature_columns_1m", []))

    if "signal_barrier" not in forbidden:
        raise ConfigError("Контракт data.yaml обязан запрещать 'signal_barrier' в forbidden_ml_columns.")

    leaked = (forbidden | unassigned) & set(feature_cols)
    if leaked:
        raise ConfigError(f"Запрещённые или неназначенные колонки попали в feature_columns_1m: {sorted(leaked)}")

    if int(rules.get("lookback_steps", 0)) != 64:
        raise ConfigError(f"Ожидалось lookback_steps == 64, получено: {rules.get('lookback_steps')}")

    cfg["resolved_paths"] = {key: resolve_path(val) for key, val in paths.items()}
    return cfg


def validate_ml_columns(
    columns: list[str] | tuple[str, ...] | set[str],
    data_contract: dict[str, Any] | None = None,
) -> None:
    """Блокирует попадание запрещённых/неназначенных колонок в признаки или таргет."""
    contract = data_contract or load_data_contract()
    schema = contract.get("schema", {})
    blocked = set(schema.get("forbidden_ml_columns", ["signal_barrier"])) | set(
        schema.get("unassigned_optional_columns", ["custom_label"])
    )
    found = sorted(blocked & set(columns))
    if found:
        raise ConfigError(f"Обнаружены запрещённые для ML колонки: {found}")

def load_direction_contract(config_path: str | Path = "configs/direction.yaml") -> dict[str, Any]:
    """Загружает и проверяет контракт разметки и признаков (configs/direction.yaml)."""
    cfg = load_yaml(config_path)
    include_rd = cfg.get("include_rd", False)
    if not isinstance(include_rd, bool):
        raise ConfigError(f"Поле include_rd в {config_path} должно быть bool, получено: {type(include_rd).__name__}")
    cfg["include_rd"] = include_rd
    return cfg


def load_timeframe_bar_duration_ms(timeframe: str) -> int:
    if timeframe == "1m":
        return int(load_direction_contract()["bar_duration_ms"])
    timeframes = load_yaml("configs/timeframes.yaml").get("timeframes", {})
    if timeframe not in timeframes:
        raise ConfigError(f"Неизвестный timeframe: {timeframe!r}")
    return int(timeframes[timeframe]["bar_duration_ms"])
