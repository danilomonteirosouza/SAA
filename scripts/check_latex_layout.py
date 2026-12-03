#!/usr/bin/env python
"""Compile a COPY of the paper with the generated artifacts and report overfull/underfull boxes.

The paper tree is never modified: it is copied (without .git) into ``--workdir``, the build's
``generated/values.tex``, ``generated/tables/*.tex`` and ``figures/rev_*.pdf`` are placed into the
copy, and ``access.tex`` and ``supplementary/*.tex`` are compiled with pdfLaTeX (+ BibTeX for the
main file).  Each Overfull/Underfull ``\\hbox`` is attributed to the generated table being read when
it occurred (if any).  Exit code 1 if any box is reported (``--tables-only`` restricts the failure
criterion to boxes inside generated tables).

    python scripts/check_latex_layout.py --paper ../overleaf --build results/paper_build_v040 --workdir <scratch>
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

BOX = re.compile(r"(Overfull|Underfull) \\[hv]box \(([^)]*)\)[^\n]*?(?:at lines? (\d+)(?:--(\d+))?)?", re.M)
OPEN_TABLE = re.compile(r"\(([^()\s]*generated[/\\]tables[/\\](rev_[A-Za-z_]+)\.tex)")


def find_pdflatex(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit
    found = shutil.which("pdflatex")
    if found:
        return found
    tiny = Path(os.environ.get("APPDATA", "")) / "TinyTeX" / "bin" / "windows" / "pdflatex.exe"
    return str(tiny) if tiny.is_file() else None


def _attribute(log: str, pos: int) -> str | None:
    """Generated table whose file is still open at ``pos`` (parenthesis balance heuristic)."""
    best = None
    for m in OPEN_TABLE.finditer(log, 0, pos):
        segment = log[m.end():pos]
        if segment.count("(") - segment.count(")") >= 0:
            best = m.group(2)
    return best


LINES = re.compile(r"at lines? (\d+)(?:--(\d+))?")
PHTABLE = re.compile(r"\\PHtable\{(rev_[A-Za-z_]+)\}")


def parse_log(path: Path, source: Path | None = None) -> list[dict]:
    """Parse box warnings; attribute each to a generated table.

    Float/paragraph warnings are reported with line numbers of the including document, so a
    ``\\PHtable{rev_x}`` within the 12 source lines preceding the reported end line identifies
    the table; otherwise the generated table file still open in the log is used.
    """
    if not path.is_file():
        return [{"kind": "missing_log", "file": str(path)}]
    log = path.read_text(encoding="latin-1")
    src_lines = source.read_text(encoding="utf-8", errors="replace").splitlines() if source and source.is_file() else []
    out = []
    for m in BOX.finditer(log):
        line_text = log[m.start(): log.find("\n", m.start())]
        lm = LINES.search(line_text)
        lo, hi = (int(lm.group(1)), int(lm.group(2) or lm.group(1))) if lm else (None, None)
        table = None
        if hi and src_lines:
            # only a \PHtable inside the reported line range (a float ends a few lines after it)
            for k in range(min(hi, len(src_lines)) - 1, max(lo - 2, hi - 13), -1):
                pm = PHTABLE.search(src_lines[k])
                if pm:
                    table = pm.group(1); break
        if table is None and (not lm or hi < 60):
            # warnings raised inside a generated table file carry that file's (small) line numbers
            table = _attribute(log, m.start())
        out.append({"kind": m.group(1), "amount": m.group(2), "lines": f"{lo}-{hi}" if lm else "", "table": table})
    return out


def _run(cmd, cwd):
    return subprocess.run(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="latin-1").returncode


def _rmtree(path: Path) -> None:
    """rmtree that also removes read-only entries (copytree preserves the read-only
    attribute of folders synced by OneDrive, and Windows refuses to delete them)."""
    import stat

    def _retry(func, p, _exc):
        os.chmod(p, stat.S_IWRITE)
        func(p)
    shutil.rmtree(path, onerror=_retry)


def check(paper: Path, build: Path, workdir: Path, pdflatex: str | None = None) -> dict:
    pdflatex = find_pdflatex(pdflatex)
    if not pdflatex:
        return {"status": "skipped", "reason": "pdflatex not found"}
    paper = Path(paper).resolve(); build = Path(build).resolve(); workdir = Path(workdir).resolve()
    if workdir == paper or paper in workdir.parents:
        raise SystemExit("--workdir must be outside the paper tree")
    copy = workdir / "paper_copy"
    if copy.exists():
        _rmtree(copy)
    shutil.copytree(paper, copy, ignore=shutil.ignore_patterns(".git", "*.aux", "*.log", "*.out", "*.toc"))
    (copy / "generated" / "tables").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(build / "generated" / "values.tex", copy / "generated" / "values.tex")
    for t in (build / "generated" / "tables").glob("*.tex"):
        shutil.copyfile(t, copy / "generated" / "tables" / t.name)
    (copy / "figures").mkdir(exist_ok=True)
    for f in (build / "figures").glob("rev_*.pdf"):
        shutil.copyfile(f, copy / "figures" / f.name)
    bibtex = str(Path(pdflatex).with_name("bibtex.exe" if pdflatex.endswith(".exe") else "bibtex"))
    report = {"status": "ok", "pdflatex": pdflatex, "documents": {}}
    flags = ["-interaction=nonstopmode", "-halt-on-error"]
    _run([pdflatex, *flags, "access.tex"], copy)
    _run([bibtex, "access"], copy)
    _run([pdflatex, *flags, "access.tex"], copy)
    rc = _run([pdflatex, *flags, "access.tex"], copy)
    report["documents"]["access.tex"] = {"exit": rc, "boxes": parse_log(copy / "access.log", copy / "access.tex"), "pdf": (copy / "access.pdf").is_file()}
    for sup in sorted((copy / "supplementary").glob("*.tex")):
        _run([pdflatex, *flags, sup.name], sup.parent)
        rc = _run([pdflatex, *flags, sup.name], sup.parent)
        report["documents"][f"supplementary/{sup.name}"] = {"exit": rc, "boxes": parse_log(sup.with_suffix(".log"), sup), "pdf": sup.with_suffix(".pdf").is_file()}
    total = [b for d in report["documents"].values() for b in d["boxes"]]
    report["boxes_total"] = len(total)
    report["boxes_in_generated_tables"] = sorted({b["table"] for b in total if b.get("table")})
    report["compile_errors"] = [k for k, d in report["documents"].items() if d["exit"] != 0 or not d["pdf"]]
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Compile a copy of the paper with generated artifacts and report box warnings.")
    ap.add_argument("--paper", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--pdflatex")
    ap.add_argument("--tables-only", action="store_true", help="fail only for boxes inside generated tables")
    a = ap.parse_args(argv)
    rep = check(Path(a.paper), Path(a.build), Path(a.workdir), a.pdflatex)
    print(json.dumps(rep, indent=2))
    if rep.get("status") != "ok":
        return 0
    if rep["compile_errors"]:
        return 1
    bad = rep["boxes_in_generated_tables"] if a.tables_only else rep["boxes_total"]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
