#!/usr/bin/env python
"""Check that the paper artifacts cover everything the manuscript uses (read-only on the paper tree).

Compares (i) every ``\\providecommand{\\ResXxx}`` in ``<paper>/generated/placeholders.tex`` and
(ii) every table (``\\PHtable{rev_*}`` / ``generated/tables/rev_*``) and figure (``rev_*.pdf``)
referenced in ``access.tex`` and ``supplementary/*.tex`` with either a built artifact folder
(``--build``, output of build_paper_artifacts.py) or, by default, the static registry of what the
analyses can emit (``saa_xai.revision.paper_registry``).  Exit code 1 if anything is missing.

    python scripts/check_paper_contract.py --paper ../overleaf [--build results/paper_build_v040]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

NON_KEYS = {"ResX"}  # generic example in the contract prose, not a value


def paper_requirements(paper: Path) -> dict:
    paper = Path(paper)
    ph = (paper / "generated" / "placeholders.tex").read_text(encoding="utf-8")
    keys = set(re.findall(r"\\providecommand\{\\(Res[A-Za-z]+)\}", ph)) - NON_KEYS
    tex = ""
    for p in [paper / "access.tex", *sorted((paper / "supplementary").glob("*.tex"))]:
        if p.is_file():
            tex += p.read_text(encoding="utf-8")
    # keys actually used in the text
    used = set(re.findall(r"\\(Res[A-Z][A-Za-z]+)", tex)) - NON_KEYS
    tables = set(re.findall(r"\\PHtable\{(rev_[A-Za-z_]+)\}", tex)) | set(re.findall(r"generated/tables/(rev_[A-Za-z_]+)", tex))
    figures = set(re.findall(r"(rev_[A-Za-z_]+)\.pdf", tex))
    return {"keys": keys | used, "tables": tables, "figures": figures}


def available(build: Path | None) -> dict:
    if build is None:
        from saa_xai.revision.paper_registry import FIGURES, KEYS, TABLES
        return {"keys": set(KEYS), "tables": set(TABLES), "figures": set(FIGURES), "source": "registry"}
    import pandas as pd
    build = Path(build)
    exact = pd.read_csv(build / "generated" / "values_exact.csv", keep_default_na=False)
    return {"keys": set(exact["key"]), "tables": {p.stem for p in (build / "generated" / "tables").glob("rev_*.tex")},
            "figures": {p.stem for p in (build / "figures").glob("rev_*.pdf")}, "source": str(build),
            "keys_without_value": sorted(exact.loc[exact["formatted"] == "n/a", "key"])}


def check(paper: Path, build: Path | None = None) -> dict:
    need = paper_requirements(paper)
    have = available(build)
    report = {"source": have["source"], "required_keys": len(need["keys"]), "required_tables": len(need["tables"]), "required_figures": len(need["figures"]),
              "missing_keys": sorted(need["keys"] - have["keys"]), "missing_tables": sorted(need["tables"] - have["tables"]),
              "missing_figures": sorted(need["figures"] - have["figures"]), "extra_keys": sorted(have["keys"] - need["keys"])}
    if "keys_without_value" in have:
        report["required_keys_without_value"] = sorted(set(have["keys_without_value"]) & need["keys"])
    report["ok"] = not (report["missing_keys"] or report["missing_tables"] or report["missing_figures"])
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Check paper placeholders/tables/figures against the artifacts.")
    ap.add_argument("--paper", required=True, help="paper root (contains access.tex and generated/placeholders.tex); read-only")
    ap.add_argument("--build", help="build folder from build_paper_artifacts.py (default: static registry)")
    a = ap.parse_args(argv)
    report = check(Path(a.paper), Path(a.build) if a.build else None)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
