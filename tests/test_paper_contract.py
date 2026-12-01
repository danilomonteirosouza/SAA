"""Contract between the analyses and the manuscript (keys, tables, figures)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT.parent / "overleaf"
sys.path.insert(0, str(ROOT / "scripts"))

from saa_xai.revision.paper_registry import FIGURES, KEYS, TABLES  # noqa: E402


@pytest.mark.skipif(not (PAPER / "generated" / "placeholders.tex").is_file(), reason="paper tree not available")
def test_registry_covers_every_placeholder_table_and_figure_of_the_manuscript():
    import check_paper_contract as cpc
    report = cpc.check(PAPER)
    assert report["required_keys"] >= 260
    assert report["missing_keys"] == [], report["missing_keys"]
    assert report["missing_tables"] == [], report["missing_tables"]
    assert report["missing_figures"] == [], report["missing_figures"]


def test_analyses_emit_only_registered_keys_tables_and_figures(tmp_path):
    # Smoke-scale end-to-end analyses (see test_revision_v040 for the run itself).
    import yaml
    from saa_xai.config import Config
    from saa_xai.pipeline import run_experiment
    from saa_xai.revision.run_all import run_all
    raw = yaml.safe_load((ROOT / "configs" / "full_smoke.yaml").read_text(encoding="utf-8"))
    raw["output"]["root"] = str(tmp_path / "run")
    raw["experiment"].update({"risk_budgets": [0.15, 0.6], "primary_alpha": 0.15, "max_recourse_instances_per_split": 3})
    run_experiment(Config(raw=raw, path=ROOT / "configs" / "full_smoke.yaml"))
    out = tmp_path / "analysis"
    run_all(results=tmp_path / "run", out=out, config=ROOT / "configs" / "full_smoke.yaml", bootstrap=20, replicates=2)
    keys = set(pd.concat([pd.read_csv(p) for p in (out / "keys").glob("*.csv")]).key)
    assert keys <= set(KEYS), sorted(keys - set(KEYS))
    assert {p.stem for p in (out / "tables").glob("rev_*.tex")} <= set(TABLES)
    assert {p.stem for p in (out / "figures").glob("rev_*.pdf")} <= set(FIGURES)
