from __future__ import annotations
import hashlib
from pathlib import Path

EXCLUDE_DIRS={'.pytest_cache','__pycache__','results','build','dist','.git','.release-check-logs'}
EXCLUDE_FILES={'.coverage','RELEASE_VALIDATION.json','ARCHIVE_VALIDATION.json','FILE_MANIFEST.sha256'}


def seal_files(root: Path) -> list[Path]:
    root=Path(root)
    out=[]
    for p in root.rglob('*'):
        if not p.is_file():
            continue
        rel=p.relative_to(root)
        if any(part in EXCLUDE_DIRS or part.endswith('.egg-info') for part in rel.parts):
            continue
        if p.name in EXCLUDE_FILES or p.suffix in {'.pyc','.pyo'}:
            continue
        out.append(p)
    return sorted(out,key=lambda x:x.relative_to(root).as_posix())


def source_tree_digest(root: Path) -> str:
    root=Path(root)
    h=hashlib.sha256()
    for p in seal_files(root):
        rel=p.relative_to(root).as_posix().encode('utf-8')
        fh=hashlib.sha256(p.read_bytes()).digest()
        h.update(len(rel).to_bytes(4,'big')); h.update(rel); h.update(fh)
    return h.hexdigest()
