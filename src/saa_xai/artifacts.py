from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import pandas as pd

from .atomic import atomic_write_csv, atomic_write_json


class ArtifactStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.csv = self.root / "csv"
        self.logs = self.root / "logs"
        self.checkpoints = self.root / "checkpoints"
        self.manifests = self.root / "manifests"
        for path in [self.csv, self.logs, self.checkpoints, self.manifests]:
            path.mkdir(parents=True, exist_ok=True)

    def write_frame(self, name: str, frame: pd.DataFrame) -> Path:
        path = self.csv / name
        atomic_write_csv(path, frame)
        return path

    def write_manifest(self, name: str, payload: dict[str, Any]) -> Path:
        path = self.manifests / name
        atomic_write_json(path, payload)
        return path
