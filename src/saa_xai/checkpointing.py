from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

from .atomic import atomic_write_json


@dataclass(frozen=True)
class CheckpointKey:
    dataset: str
    model: str
    seed: int
    generator: str
    alpha: float

    def slug(self) -> str:
        alpha = str(self.alpha).replace(".", "p")
        return f"{self.dataset}__{self.model}__seed{self.seed}__{self.generator}__a{alpha}"


class CheckpointStore:
    def __init__(self, root: Path, *, run_fingerprint: str | None = None):
        self.root = Path(root)
        self.run_fingerprint = run_fingerprint
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, key: CheckpointKey) -> Path:
        return self.root / f"{key.slug()}.json"

    def is_complete(self, key: CheckpointKey) -> bool:
        path = self.path_for(key)
        if not path.exists():
            return False
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return False
        fingerprint_ok = self.run_fingerprint is None or payload.get("run_fingerprint") == self.run_fingerprint
        return payload.get("status") == "complete" and payload.get("key") == asdict(key) and fingerprint_ok

    def mark_complete(self, key: CheckpointKey, payload: dict[str, Any] | None = None) -> Path:
        path = self.path_for(key)
        atomic_write_json(path, {"status": "complete", "key": asdict(key), "run_fingerprint": self.run_fingerprint, "payload": payload or {}})
        return path
