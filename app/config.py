from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = Path("config/config.yaml")


def load_yaml_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path or DEFAULT_CONFIG_PATH)
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def save_yaml_config(path: str | Path, data: dict[str, Any]) -> None:
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, allow_unicode=True, sort_keys=False)


def load_people_config(path: str | Path) -> list[dict[str, Any]]:
    people_path = Path(path)
    if not people_path.exists():
        return []
    with people_path.open("r", encoding="utf-8") as file:
        content = yaml.safe_load(file) or {}
    return content.get("people", [])


def save_people_config(path: str | Path, people: list[dict[str, Any]]) -> None:
    people_path = Path(path)
    people_path.parent.mkdir(parents=True, exist_ok=True)
    with people_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump({"people": people}, file, allow_unicode=True, sort_keys=False)


def ensure_runtime_dirs(config: dict[str, Any]) -> None:
    storage = config.get("storage", {})
    db_path = Path(storage.get("db_path", "data/db/officevision_sentinel.db"))
    snapshot_dir = Path(storage.get("snapshot_dir", "data/snapshots"))
    db_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    Path("data/faces").mkdir(parents=True, exist_ok=True)


def normalize_video_source(source: Any) -> Any:
    if isinstance(source, str) and source.isdigit():
        return int(source)
    return source
