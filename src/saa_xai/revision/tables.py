"""Booktabs ``tabular`` writers (no float/caption/label; the paper wraps them)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence


def pct(v, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "--"
    return f"{100.0 * float(v):.{digits}f}"


def dec(v, digits: int = 4) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "--"
    return f"{float(v):.{digits}f}"


def integer(v) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "--"
    return f"{int(round(float(v))):,}".replace(",", "{,}")


def write_tabular(path: Path, colspec: str, header: Sequence[str], rows: Sequence[Sequence[str]], *,
                  midrules_after: Sequence[int] = (), notes: str | None = None) -> Path:
    lines = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", " & ".join(header) + r" \\", "\\midrule"]
    for i, row in enumerate(rows):
        lines.append(" & ".join(str(c) for c in row) + r" \\")
        if i in set(midrules_after) and i != len(rows) - 1:
            lines.append("\\midrule")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    text = "\n".join(lines) + "\n"
    if notes:
        text = f"% {notes}\n" + text
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
