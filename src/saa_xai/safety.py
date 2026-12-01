from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from . import __version__

OUTPUT_SENTINEL = ".saa-output-root.json"


def _resolved(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def assert_safe_output_root(path: str | Path, *, project_root: str | Path | None = None) -> Path:
    """Reject output roots that could destroy source, home, or filesystem roots.

    Existing non-empty directories are deletable only when they carry the SAA
    sentinel written by :func:`mark_output_root`. This converts recursive
    deletion from an implicit assumption into an explicit ownership contract.
    """
    target = _resolved(path)
    home = Path.home().resolve()
    cwd = Path.cwd().resolve()
    project = _resolved(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
    forbidden = {Path(target.anchor).resolve(), home, cwd, project, project.parent.resolve()}
    if target in forbidden:
        raise ValueError(f"Unsafe output root refused: {target}")
    # Never allow deletion of an ancestor of source/home/cwd.
    for protected in (home, cwd, project):
        try:
            protected.relative_to(target)
        except ValueError:
            continue
        raise ValueError(f"Output root is an ancestor of protected path {protected}: {target}")
    if len(target.parts) < 3:
        raise ValueError(f"Output root is too shallow for recursive deletion: {target}")
    return target


def mark_output_root(path: str | Path, *, scientific_fingerprint: str) -> None:
    target = assert_safe_output_root(path)
    target.mkdir(parents=True, exist_ok=True)
    payload = {
        "owner": "selective-actionability-assurance",
        "scientific_fingerprint": str(scientific_fingerprint),
    }
    (target / OUTPUT_SENTINEL).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def owned_output_root(path: str | Path) -> bool:
    target = _resolved(path)
    marker = target / OUTPUT_SENTINEL
    if not marker.is_file():
        return False
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
    except Exception:
        return False
    return payload.get("owner") == "selective-actionability-assurance"


def archived_run_version(path: str | Path) -> str | None:
    """Version of a *completed* run in ``path`` when it differs from this package.

    Completed runs of earlier package versions (e.g. the archived v0.3.4 FULL in
    ``results/full``) must never be erased by a fresh run of newer code.
    """
    manifest = _resolved(path) / "manifests" / "run_manifest.json"
    if not manifest.is_file():
        return None
    try:
        version = str(json.loads(manifest.read_text(encoding="utf-8")).get("version", ""))
    except Exception:
        return None
    return version if version and version != __version__ else None


def prepare_fresh_output_root(path: str | Path, *, scientific_fingerprint: str, project_root: str | Path | None = None) -> Path:
    target = assert_safe_output_root(path, project_root=project_root)
    if target.exists():
        entries = list(target.iterdir())
        if entries and not owned_output_root(target):
            raise RuntimeError(
                f"Refusing to delete existing directory without {OUTPUT_SENTINEL}: {target}"
            )
        archived = archived_run_version(target)
        if archived is not None:
            raise RuntimeError(
                f"Refusing to delete a completed run produced by package version {archived} "
                f"(current {__version__}): {target}. Archived results are read-only; choose a new output root."
            )
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    mark_output_root(target, scientific_fingerprint=scientific_fingerprint)
    return target


def assert_resume_output_root(path: str | Path, *, project_root: str | Path | None = None) -> Path:
    target = assert_safe_output_root(path, project_root=project_root)
    if not target.exists() or not owned_output_root(target):
        raise RuntimeError(f"Resume requires an owned SAA output root with {OUTPUT_SENTINEL}: {target}")
    return target
