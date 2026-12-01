from pathlib import Path
import pandas as pd
import yaml

from saa_xai.config import load_config
from saa_xai.pipeline import run_experiment


def _small_config(root: Path, output: Path, path: Path):
    raw = yaml.safe_load((root / "configs/demo.yaml").read_text())
    raw["output"]["root"] = str(output)
    raw["compute"]["backend"] = "cpu"
    raw["experiment"]["domains"] = ["credit_scm"]
    raw["experiment"]["models"] = ["logistic"]
    raw["experiment"]["seeds"] = [17]
    raw["experiment"]["risk_budgets"] = [0.20]
    raw["experiment"]["primary_alpha"] = 0.20
    raw["experiment"]["samples_per_domain"] = 260
    raw["experiment"]["oracle_samples"] = 20
    raw["experiment"]["robustness_samples"] = 8
    raw["experiment"]["max_recourse_instances_per_split"] = 5
    raw["experiment"]["generators"] = ["coordinate"]
    raw["experiment"]["baseline_methods"] = ["cost"]
    raw["experiment"]["cross_generator"] = False
    raw["experiment"]["shift_magnitudes"] = []
    path.write_text(yaml.safe_dump(raw))
    return load_config(path)


def _canonical_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    # Runtime wall-clock duration is intentionally not deterministic.
    timing = [c for c in frame.columns if c == "seconds" or c.startswith("seconds_")]
    if timing:
        frame = frame.drop(columns=timing)
    columns = list(frame.columns)
    if frame.empty:
        return frame
    return frame.sort_values(columns, kind="mergesort", na_position="first").reset_index(drop=True)


def test_full_scientific_artifacts_are_reproducible_for_same_config(tmp_path):
    root = Path(__file__).resolve().parents[1]
    out_a, out_b = tmp_path / "a", tmp_path / "b"
    cfg_a = _small_config(root, out_a, tmp_path / "a.yaml")
    cfg_b = _small_config(root, out_b, tmp_path / "b.yaml")
    assert cfg_a.scientific_fingerprint == cfg_b.scientific_fingerprint
    run_experiment(cfg_a)
    run_experiment(cfg_b)
    names_a = sorted(p.name for p in (out_a / "csv").glob("*.csv"))
    names_b = sorted(p.name for p in (out_b / "csv").glob("*.csv"))
    assert names_a == names_b
    for name in names_a:
        pd.testing.assert_frame_equal(
            _canonical_csv(out_a / "csv" / name),
            _canonical_csv(out_b / "csv" / name),
            check_dtype=False,
            check_exact=True,
        )
