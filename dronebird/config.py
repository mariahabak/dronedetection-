"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

Read-only access to a JSON configuration file.
A new experiment is a new JSON file in configs/, never a code change.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

_MISSING = object()


class ExperimentConfig:
    """Read-only view of a (nested) JSON configuration."""

    def __init__(self, values: dict[str, Any], source: Path | None = None) -> None:
        self._values = copy.deepcopy(values)
        self._source = source

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        path = Path(path)
        with path.open("r", encoding="utf-8") as handle:
            return cls(json.load(handle), source=path)

    def get(self, key: str, default: Any = _MISSING) -> Any:
        """Return a copy of a value; raise KeyError when it is missing and no default is given."""
        if key in self._values:
            return copy.deepcopy(self._values[key])
        if default is _MISSING:
            raise KeyError(f"Missing configuration key '{key}' in {self._source}")
        return default

    def section(self, key: str) -> "ExperimentConfig":
        return ExperimentConfig(self.get(key), source=self._source)

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._values)

    @property
    def source(self) -> Path | None:
        return self._source
