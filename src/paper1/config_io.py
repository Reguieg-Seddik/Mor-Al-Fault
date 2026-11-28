"""Load the JSON-compatible YAML files without a PyYAML dependency."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_yaml_compatible(path: str | Path) -> dict[str, Any]:
    """Load configuration files written in the JSON subset of YAML 1.2."""

    with Path(path).open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Expected an object at the root of {path}")
    return data


def dump_json(path: str | Path, data: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True)
        stream.write("\n")

