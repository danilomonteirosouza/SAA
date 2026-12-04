"""Booktabs ``tabular`` writers (no float/caption/label; the paper wraps them)."""
from __future__ import annotations

import math
import re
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


COLSEP = r"@{\hspace{3pt}}"


def alpha_label(a: float) -> str:
    """Risk budget as printed in tables (IEEE style, leading zero, at least two decimals): 0.05, 0.075, 0.10, 0.15."""
    s = f"{float(a):.3f}".rstrip("0")
    return s + "0" * max(0, 4 - len(s))


def normalize_colspec(colspec: str) -> str:
    """Compact, layout-safe column specification.

    * letter-only specs (``lrrr``) get 3 pt inter-column space and no outer padding, so that the
      single-column tables fit ``\\columnwidth`` in ``\\scriptsize``;
    * every ``p{..}`` column is ragged-right (``>{\\raggedright\\arraybackslash}``) to avoid
      underfull boxes from justified narrow cells.
    """
    spec = colspec
    if re.fullmatch(r"[lrc]+", spec):
        spec = "@{}" + COLSEP.join(spec) + "@{}"
    spec = re.sub(r"(?<!arraybackslash\})(?<![A-Za-z])p\{", lambda m: r">{\raggedright\arraybackslash}p{", spec)
    return spec


def write_tabular(path: Path, colspec: str, header: Sequence[str], rows: Sequence[Sequence[str]], *,
                  midrules_after: Sequence[int] = (), notes: str | None = None) -> Path:
    colspec = normalize_colspec(colspec)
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
