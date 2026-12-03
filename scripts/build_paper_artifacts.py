#!/usr/bin/env python
"""Build the paper artifacts (values.tex, tables, figures) from completed revision analyses.

Inputs are one or more analysis directories produced by
``python -m saa_xai.revision.run_all`` (each holding ``keys/``, ``tables/`` and
``figures/``).  Outputs under ``--target``:

* ``generated/values.tex``      -- ``\\def\\ResXxx{...}`` for every key (formatted as documented
                                   in INTERFACE_RESULTADOS.md);
* ``generated/values_exact.csv`` -- exact unrounded value, format, analysis and source of every key;
* ``generated/tables/rev_*.tex`` -- booktabs ``tabular`` environments only;
* ``figures/rev_*.pdf``          -- vector figures (PNG previews are not copied);
* ``generated/missing_keys.txt`` -- contract keys without a value (when ``--contract`` is given).

Optionally runs the analyses first (``--results`` plus the analysis options).
Writing into a directory whose path contains ``overleaf`` requires
``--allow-overleaf`` (safety guard).

Example (validation into a temporary folder)::

    python scripts/build_paper_artifacts.py --analysis results/full_v040/revision --target C:/tmp/paper_build \
        --contract "../INTERFACE_RESULTADOS.md"
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from saa_xai.revision.keys import check_formatted, collect_keys, write_values_tex  # noqa: E402


def contract_keys(path: Path) -> list[str]:
    """Keys named in the contract.  The prose abbreviates families as ``\\Stem{A,B}{C,D}``
    (expanded to every combination), ``\\Stem{...}`` (members listed elsewhere) and
    ``\\Stem*`` (wildcard); the latter two name no key by themselves."""
    from itertools import product
    text = Path(path).read_text(encoding="utf-8")
    keys = set()
    for m in re.finditer(r"\\(Res[A-Za-z]+)((?:\{[^{}]*\}[A-Za-z]*)*)(\*?)", text):
        stem, tail, star = m.group(1), m.group(2), m.group(3)
        # "ResX" is the generic example used in the contract's prose, not a key.
        if stem == "ResX" or star:
            continue
        tokens = re.findall(r"\{([^{}]*)\}|([A-Za-z]+)", tail)  # (brace group, literal) pairs
        braces = [b for b, lit in tokens if not lit]
        if any("..." in b or "…" in b for b in braces):
            continue
        if braces and all(re.fullmatch(r"[A-Za-z]+(,[A-Za-z]+)*", b) for b in braces):
            options = [[lit] if lit else b.split(",") for b, lit in tokens]
            keys.update(stem + "".join(c) for c in product(*options))
        else:
            keys.add(stem)
    return sorted(keys)


_NEG_NUMBER = re.compile(r"(?<![\w\\{-])-(?=\.?\d)")


def typeset_minus(tex: str) -> str:
    """Typeset the sign of negative numbers in text mode as a minus (``\\ensuremath{-}``)
    instead of a hyphen.  Comment lines and math mode (``$...$``) are left unchanged, as are
    hyphens inside words, ranges (``--``) and command arguments.  Idempotent."""
    out = []
    for line in tex.splitlines(keepends=True):
        if line.lstrip().startswith("%"):
            out.append(line); continue
        parts = re.split(r"((?<!\\)\$)", line)
        in_math = False
        for i, part in enumerate(parts):
            if part == "$":
                in_math = not in_math
            elif not in_math:
                parts[i] = _NEG_NUMBER.sub(lambda _m: r"\ensuremath{-}", part)
        out.append("".join(parts))
    return "".join(out)


def _typeset_values_minus(path: Path) -> None:
    """``\\def\\ResX{-0.05}`` -> ``\\def\\ResX{\\ensuremath{-}0.05}``."""
    with open(path, encoding="utf-8", newline="") as f:
        text = f.read()
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(re.sub(r"(\\def\\Res[A-Za-z]+\{)-(?=\.?\d)", lambda m: m.group(1) + r"\ensuremath{-}", text))


def _copy_table(src: Path, dst: Path) -> None:
    with open(src, encoding="utf-8", newline="") as f:
        text = f.read()
    with open(dst, "w", encoding="utf-8", newline="") as f:
        f.write(typeset_minus(text))


def build(analysis_dirs: list[Path], target: Path, *, contract: Path | None = None, allow_overleaf: bool = False) -> dict:
    target = Path(target).resolve()
    if "overleaf" in str(target).lower() and not allow_overleaf:
        raise SystemExit(f"Refusing to write into an Overleaf tree without --allow-overleaf: {target}")
    keys = collect_keys([Path(d) / "keys" for d in analysis_dirs])
    bad = check_formatted(keys)
    if bad:
        raise SystemExit("Values violate the contract formats: " + "; ".join(bad[:20]))
    gen = target / "generated"
    (gen / "tables").mkdir(parents=True, exist_ok=True)
    (target / "figures").mkdir(parents=True, exist_ok=True)
    write_values_tex(keys, gen / "values.tex")
    _typeset_values_minus(gen / "values.tex")
    keys.to_csv(gen / "values_exact.csv", index=False)
    tables, figures = [], []
    for d in analysis_dirs:
        for p in sorted((Path(d) / "tables").glob("rev_*.tex")):
            _copy_table(p, gen / "tables" / p.name); tables.append(p.name)
        for p in sorted((Path(d) / "figures").glob("rev_*.pdf")):
            shutil.copyfile(p, target / "figures" / p.name); figures.append(p.name)
    missing = []
    if contract:
        produced = set(keys["key"])
        missing = [k for k in contract_keys(contract) if k not in produced]
        (gen / "missing_keys.txt").write_text("\n".join(missing) + ("\n" if missing else ""), encoding="utf-8")
    nan_keys = sorted(keys.loc[keys["formatted"] == "n/a", "key"].tolist())
    return {"keys": int(len(keys)), "tables": tables, "figures": figures, "missing_contract_keys": missing, "keys_without_value": nan_keys, "target": str(target)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build values.tex, tables and figures for the paper from revision analyses.")
    ap.add_argument("--analysis", action="append", required=False, help="analysis directory (repeatable)")
    ap.add_argument("--target", required=True, help="output directory (receives generated/ and figures/)")
    ap.add_argument("--contract", help="INTERFACE_RESULTADOS.md, to list contract keys without values")
    ap.add_argument("--allow-overleaf", action="store_true")
    ap.add_argument("--results", help="optional: run the analyses on this run root first (output in --analysis or <results>/revision)")
    ap.add_argument("--gatecal"); ap.add_argument("--mc"); ap.add_argument("--compare-with"); ap.add_argument("--config")
    a = ap.parse_args(argv)
    dirs = [Path(d) for d in (a.analysis or [])]
    if a.results:
        from saa_xai.revision.run_all import run_all
        out = dirs[0] if dirs else Path(a.results) / "revision"
        run_all(results=Path(a.results), out=out, gatecal=Path(a.gatecal) if a.gatecal else None, mc=Path(a.mc) if a.mc else None,
                compare_with=Path(a.compare_with) if a.compare_with else None, config=Path(a.config) if a.config else None)
        dirs = dirs or [out]
    if not dirs:
        ap.error("--analysis or --results is required")
    summary = build(dirs, Path(a.target), contract=Path(a.contract) if a.contract else None, allow_overleaf=a.allow_overleaf)
    print(f"keys={summary['keys']} tables={len(summary['tables'])} figures={len(summary['figures'])} "
          f"missing_contract_keys={len(summary['missing_contract_keys'])} keys_without_value={len(summary['keys_without_value'])}")
    if summary["missing_contract_keys"]:
        print("missing:", ", ".join(summary["missing_contract_keys"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
