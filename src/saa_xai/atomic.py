from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Callable

import pandas as pd


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _temporary_path(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    return Path(name)


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    path = Path(path)
    temporary = _temporary_path(path)
    try:
        temporary.write_text(text, encoding=encoding)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(Path(path), json.dumps(payload, indent=2, sort_keys=True, default=str))


def atomic_write_csv(path: Path, frame: pd.DataFrame) -> None:
    path = Path(path)
    temporary = _temporary_path(path)
    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_external_save(path: Path, writer: Callable[[Path], None]) -> None:
    path = Path(path)
    temporary = _temporary_path(path)
    try:
        writer(temporary)
        if not temporary.exists() or temporary.stat().st_size == 0:
            raise RuntimeError(f"Writer did not create a non-empty file for {path}")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
