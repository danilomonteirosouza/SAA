"""Tests for the v0.4.0 revision code (comparators, LOGO, statistics, sharding, offline analyses)."""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from saa_xai.baselines import reachml_aggregate
from saa_xai.config import Config, load_config
from saa_xai.cross_generator import leave_one_generator_out
from saa_xai.inference import original_family, posthoc_families
from saa_xai.pipeline import _ablation_variants, rule_if_ca_ir_score, run_experiment, signals_mean_score
from saa_xai.revision.keys import KeyStore, format_value

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ unit tests
def test_reachml_aggregations_exact_formulas():
    R = np.array([[0.2, 0.6, 0.9], [0.5, 0.5, 0.5], [0.3, 0.8, 0.1]])
    M = np.array([[True, True, False], [False, False, False], [True, False, True]])
    D = np.array([[1.0, 3.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert np.allclose(reachml_aggregate(R, M, D, "max"), [1 - 0.6, 1.0, 1 - 0.3])
    assert np.allclose(reachml_aggregate(R, M, D, "mean"), [1 - 0.4, 1.0, 1 - 0.2])
    assert np.allclose(reachml_aggregate(R, M, D, "min"), [1 - 0.2, 1.0, 1 - 0.1])
    # weighted by |delta|; all-zero weights fall back to the plain mean
    assert np.allclose(reachml_aggregate(R, M, D, "wmean"), [1 - (0.2 + 3 * 0.6) / 4, 1.0, 1 - 0.2])
    assert np.allclose(reachml_aggregate(R, M, D, "noisyor"), [1 - (1 - 0.8 * 0.4), 1.0, 1 - (1 - 0.7 * 0.9)])
    assert np.allclose(reachml_aggregate(R, M, D, "product"), [1 - 0.12, 1.0, 1 - 0.03])
    with pytest.raises(ValueError):
        reachml_aggregate(R, M, D, "median")


def test_rule_and_signal_mean_scores():
    E = np.array([[1.0, 0.5, 0.5, 0.5, math.exp(-1), 0.8], [1.0, 0.5, 0.5, 0.5, 0.3, 0.9], [0.5, 1, 1, 1, 1, 1]])
    assert rule_if_ca_ir_score(E).tolist() == [0.0, 1.0, 1.0]
    assert np.allclose(signals_mean_score(E), 1 - E.mean(axis=1))


def test_joint_ablation_variants_cover_overlap_sets():
    variants = dict(_ablation_variants())
    assert variants["only_CC_PL_NE"].tolist() == [1, 2, 3]
    assert variants["only_IF_CA_IR"].tolist() == [0, 4, 5]
    assert variants["no_CA_IR"].tolist() == [0, 1, 2, 3]
    assert "SAA_full" in variants and all(f"only_{n}" in variants for n in ("individual_feasibility", "implementation_robustness"))
    assert len(variants) == 1 + 6 + 5 + 6


def test_logo_uses_held_out_risk_cal_family_with_at_most_six_thresholds():
    rng = np.random.default_rng(3)
    splits = ["assurance_train", "risk_cal", "gate_cal", "test"]
    gens = ["a", "b", "c"]
    e = {s: {g: rng.normal(size=(120, 6)) for g in gens} for s in splits}
    y = {s: {g: e[s][g][:, 0] > -0.5 for g in gens} for s in splits}
    res = leave_one_generator_out(evidence=e, actionable=y, alpha=0.3, delta=0.1, seed=1, min_accept=2, threshold_points=5)
    assert len(res) == 3
    assert all(1 <= r.threshold_family_size <= 6 for r in res)
    assert all(r.transfer_mode == "risk_model_unseen_generator_own_riskcal_thresholds" for r in res)
    assert all(r.gate_cal_n == 120 for r in res)


def _toy_baseline():
    rows = []
    rng = np.random.default_rng(0)
    for d in [f"d{i}_scm" for i in range(6)]:
        for alpha in (0.05, 0.15):
            for method, shift in (("SAA", 0.2), ("reachml_responsiveness_official", 0.0), ("cost", 0.1), ("sup__cost", 0.05), ("reachml_agg_mean", 0.01), ("no_gate", 0)):
                rows.append({"dataset": d, "analysis_scope": "primary", "alpha": alpha, "method": method,
                             "coverage": shift + rng.uniform(0, 0.01), "useful_coverage": shift, "narr": 0.1, "aurc": 0.8 - shift})
    return pd.DataFrame(rows)


def test_original_family_excludes_revision_methods_and_posthoc_is_separate():
    base = _toy_baseline()
    orig = original_family(base, primary_alpha=0.05, primary_metric="coverage", primary_comparator="reachml_responsiveness_official",
                           original_methods=["reachml_responsiveness_official", "cost"])
    assert set(orig.comparison) == {"SAA_vs_reachml_responsiveness_official", "SAA_vs_cost"}
    assert (orig.analysis_role == "confirmatory").sum() == 1
    ph = posthoc_families(base, primary_alpha=0.05, primary_comparator="reachml_responsiveness_official")
    reduced = ph[ph.family == "posthoc_reduced_vs_primary"]
    assert len(reduced) == 3 and set(reduced.metric) == {"aurc", "coverage", "useful_coverage"}
    assert (reduced.metric == "aurc").sum() == 1  # AURC counted once
    # Six favourable domains: p = 1/64; Holm with m = 3 -> 3/64 < 0.05.
    assert np.isclose(reduced.p_value_holm.min(), 3 / 64)
    assert set(ph.family) >= {"posthoc_supervised", "posthoc_reachml_aggregation"}
    assert (ph.analysis_role == "posthoc").all()


def test_keystore_formats_and_rejects_digits():
    ks = KeyStore("t")
    ks.add("ResCovSaaAlphaFifteen", 0.022277777, "pct3")
    ks.add("ResNumCandidates", 1467246, "int")
    assert ks.rows[0]["formatted"] == "2.228"
    assert ks.rows[1]["formatted"] == "1{,}467{,}246"
    assert format_value(float("nan"), "dec4") == "n/a"
    with pytest.raises(ValueError):
        ks.add("ResCov15", 0.1, "pct3")


def test_parse_seeds_and_validation():
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_revision as rr
    assert rr.parse_seeds("30") == list(range(1, 31))
    assert rr.parse_seeds("1-3,7") == [1, 2, 3, 7]
    for bad in ("0", "-1", "3-1", "1,1", "a"):
        with pytest.raises(Exception):
            rr.parse_seeds(bad)


def test_archived_run_is_never_deleted(tmp_path):
    from saa_xai.safety import mark_output_root, prepare_fresh_output_root
    root = tmp_path / "archived" / "run"
    mark_output_root(root, scientific_fingerprint="x")
    (root / "manifests").mkdir(parents=True)
    (root / "manifests" / "run_manifest.json").write_text(json.dumps({"version": "0.3.4"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="0.3.4"):
        prepare_fresh_output_root(root, scientific_fingerprint="x")
    assert root.exists()


# ------------------------------------------------------------------ end-to-end on the FULL smoke config
def _smoke_config(tmp_path: Path, name: str, **overrides) -> Config:
    raw = yaml.safe_load((ROOT / "configs" / "full_smoke.yaml").read_text(encoding="utf-8"))
    raw["output"]["root"] = str(tmp_path / name)
    raw["experiment"].update(overrides)
    return Config(raw=raw, path=ROOT / "configs" / "full_smoke.yaml")


@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("smoke_v040")
    cfg = _smoke_config(tmp, "full", risk_budgets=[0.2, 0.6], primary_alpha=0.2, max_recourse_instances_per_split=4)
    run_experiment(cfg)
    return cfg, tmp / "full"


def test_smoke_emits_revision_artifacts(smoke_run):
    cfg, root = smoke_run
    base = pd.read_csv(root / "csv" / "baseline_results.csv")
    methods = set(base.method)
    assert {"sup__cost", "sup__all_comparators", "sup__saa_plus_all", "rule_if_ca_ir", "signals_mean_unsupervised"} <= methods
    scores = pd.read_csv(root / "csv" / "candidate_scores.csv")
    assert set(scores.split) == {"assurance_train", "risk_cal", "gate_cal", "test"}
    labels = pd.read_csv(root / "csv" / "actionability_labels.csv")
    assert len(scores) == len(labels)
    st = pd.read_csv(root / "csv" / "statistical_tests.csv")
    assert not st.comparison.str.contains("sup__|rule_|reachml_agg", regex=True).any()
    assert (pd.read_csv(root / "csv" / "statistical_tests_posthoc.csv").analysis_role == "posthoc").all()
    cg = pd.read_csv(root / "csv" / "cross_generator_results.csv")
    assert (cg.threshold_family_size <= 6).all()
    rt = pd.read_csv(root / "csv" / "runtime_metrics.csv")
    assert {"seconds_generation", "seconds_oracle", "seconds_evidence", "seconds_baselines"} <= set(rt.columns)
    abl = pd.read_csv(root / "csv" / "ablation_results.csv")
    assert {"only_CC_PL_NE", "only_IF_CA_IR"} <= set(abl.ablation)


def test_offline_refit_reproduces_pipeline_scores_and_coverage(smoke_run):
    from saa_xai.revision.data import RunData
    from saa_xai.revision.refit import evaluate_certification, refit_all_blocks
    cfg, root = smoke_run
    run = RunData(root)
    cand = run.candidates
    refit = refit_all_blocks(cand, out_col="off", raw_col=None)
    sc = run.read("candidate_scores.csv")
    m = refit.merge(sc, on=["dataset", "model", "seed", "split", "generator", "instance_id"])
    assert np.nanmax(np.abs(m.off - m.saa)) < 1e-9
    exp = cfg.experiment
    res = evaluate_certification(refit, "off", alphas=exp["risk_budgets"], delta=exp["confidence_delta"], min_accept=exp["min_gate_accept"], points=5)
    base = run.read("baseline_results.csv")
    saa = base[base.method == "SAA"][["dataset", "model", "seed", "alpha", "generator", "coverage"]]
    j = saa.merge(res, on=["dataset", "model", "seed", "alpha", "generator"], suffixes=("_pipe", "_off"))
    assert len(j) == len(saa) and np.allclose(j.coverage_pipe, j.coverage_off)


def test_compare_runs_with_itself_is_zero(smoke_run):
    from saa_xai.revision.compare_runs import compare_baseline, compare_candidates, summarize
    from saa_xai.revision.data import RunData
    _, root = smoke_run
    a, b = RunData(root), RunData(root)
    s = summarize(compare_baseline(a, b))
    assert len(s) and all((s[c] == 0).all() for c in s.columns if c.startswith("max_absdiff"))
    cand = compare_candidates(a, b)
    assert all(v == 0 for f in cand.values() for v in f["max_abs_diff"].values())


def test_sharded_run_plus_merge_equals_unsharded(smoke_run, tmp_path):
    from saa_xai.merge import merge_shards
    cfg, root = smoke_run
    domains = cfg.experiment["domains"]
    shards = []
    for i, part in enumerate((domains[:3], domains[3:])):
        raw = copy.deepcopy(cfg.raw); raw["output"]["root"] = str(tmp_path / f"shard{i}")
        run_experiment(Config(raw=raw, path=cfg.path), shard={"domains": part})
        shards.append(tmp_path / f"shard{i}")
    merge_shards(cfg, shards, tmp_path / "merged")
    key = ["dataset", "model", "seed", "alpha", "generator", "method"]
    a = pd.read_csv(root / "csv" / "baseline_results.csv").sort_values(key).reset_index(drop=True)
    b = pd.read_csv(tmp_path / "merged" / "csv" / "baseline_results.csv").sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=0, atol=1e-12)
    s1 = pd.read_csv(root / "csv" / "statistical_tests.csv"); s2 = pd.read_csv(tmp_path / "merged" / "csv" / "statistical_tests.csv")
    pd.testing.assert_frame_equal(s1, s2)


def test_gatecal_prefix_equals_separate_cap(tmp_path):
    small = _smoke_config(tmp_path, "cap2", domains=["credit_scm"], primary_inference_domains=["credit_scm"], max_recourse_instances_per_split=3,
                          cross_generator=False, shift_magnitudes=[0.1], risk_budgets=[0.6], primary_alpha=0.6)
    small.raw["profile"] = "exploratory"
    small.raw["experiment"].update({"gate_cal_extra_samples": 60, "split_instance_caps": {"gate_cal": 2}})
    run_experiment(Config(raw=small.raw, path=small.path))
    big = copy.deepcopy(small.raw); big["output"]["root"] = str(tmp_path / "cap6")
    big["experiment"].update({"split_instance_caps": {"gate_cal": 6}, "gate_cal_size_grid": [2, 6]})
    run_experiment(Config(raw=big, path=small.path))
    a = pd.read_csv(tmp_path / "cap2" / "csv" / "baseline_results.csv")
    b = pd.read_csv(tmp_path / "cap6" / "csv" / "gatecal_scaling_results.csv")
    b = b[b.gate_cal_cap == 2]
    m = a.merge(b, on=["dataset", "model", "seed", "alpha", "generator", "method"], suffixes=("_sep", "_prefix"))
    assert len(m) > 0
    assert np.allclose(m.coverage_sep, m.coverage_prefix)
    assert (m.gate_cal_n_sep == m.gate_cal_n_prefix).all()


def test_revision_analyses_and_paper_build_run_on_smoke(smoke_run, tmp_path):
    from saa_xai.revision.run_all import run_all
    _, root = smoke_run
    out = tmp_path / "analysis"
    m = run_all(results=root, out=out, config=ROOT / "configs" / "full_smoke.yaml", bootstrap=50, replicates=3)
    errors = {k: v for k, v in m["analyses"].items() if v["status"] == "error"}
    assert not errors, {k: v["error"] for k, v in errors.items()}
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_paper_artifacts as bpa
    summary = bpa.build([out], tmp_path / "paper")
    text = (tmp_path / "paper" / "generated" / "values.tex").read_text(encoding="utf-8")
    assert "\\def\\ResConfP{" in text and summary["keys"] > 50
    assert (tmp_path / "paper" / "generated" / "tables" / "rev_stage_decomposition.tex").exists()
    with pytest.raises(SystemExit):
        bpa.build([out], tmp_path / "overleaf_copy")


# ------------------------------------------------------------------ v1.2 audit corrections
def test_values_tex_follows_contract_formats(smoke_run, tmp_path):
    """E1: every macro definition in values.tex must use the declared format (int, pct3, pval, ...)."""
    import re as _re
    from saa_xai.revision.keys import FORMAT_PATTERNS
    from saa_xai.revision.run_all import run_all
    _, root = smoke_run
    out = tmp_path / "analysis"
    run_all(results=root, out=out, config=ROOT / "configs" / "full_smoke.yaml", bootstrap=20, replicates=2,
            only=["main", "statistics", "design", "iid", "family_size", "dependence"])
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_paper_artifacts as bpa
    bpa.build([out], tmp_path / "paper")
    exact = pd.read_csv(tmp_path / "paper" / "generated" / "values_exact.csv", dtype=str, keep_default_na=False).set_index("key")
    text = (tmp_path / "paper" / "generated" / "values.tex").read_text(encoding="utf-8")
    defs = dict(_re.findall(r"\\def\\(Res[A-Za-z]+)\{(.*)\}", text))
    assert len(defs) == len(exact) > 10
    for key, value in defs.items():
        fmt = exact.loc[key, "format"]
        if fmt == "text" or value == "n/a":
            continue
        # negative signs are typeset as a minus in values.tex; values_exact.csv keeps the plain hyphen
        assert value.replace("\\ensuremath{-}", "-") == exact.loc[key, "formatted"], (key, value)
        assert _re.fullmatch(FORMAT_PATTERNS[fmt], value.replace("\\ensuremath{-}", "-")), (key, value, fmt)
    assert defs["ResMinGateAccept"] == "1"  # smoke config min_gate_accept=1 -> integer text


def test_typeset_minus_only_changes_text_mode_number_signs():
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_paper_artifacts as bpa
    src = ("% comment -1.5 stays\n"
           "ICC & -0.0466 & -- \\\\\n"
           "x & [-4.5, 4.5] & $z=-2.656$, $e^{-1}$ & 1--30 & well-1 & \\hspace{-3pt} & (-.5)\n")
    out = bpa.typeset_minus(src)
    assert out == ("% comment -1.5 stays\n"
                   "ICC & \\ensuremath{-}0.0466 & -- \\\\\n"
                   "x & [\\ensuremath{-}4.5, 4.5] & $z=-2.656$, $e^{-1}$ & 1--30 & well-1 & \\hspace{-3pt} & (\\ensuremath{-}.5)\n")
    assert bpa.typeset_minus(out) == out


def test_colspec_normalisation_is_compact_and_ragged():
    from saa_xai.revision.tables import normalize_colspec
    assert normalize_colspec("lrr") == r"@{}l@{\hspace{3pt}}r@{\hspace{3pt}}r@{}"
    out = normalize_colspec("@{}p{2cm}p{3cm}@{}")
    assert out.count(r">{\raggedright\arraybackslash}p{") == 2
    assert normalize_colspec(out) == out


def test_deff_one_equals_clopper_pearson():
    from saa_xai.revision.analyses_design import make_deff_certifier
    from saa_xai.risk_control import certify_thresholds
    rng = np.random.default_rng(4)
    scores = rng.uniform(size=200); failure = (rng.uniform(size=200) < scores * 0.3).astype(int)
    thr = np.quantile(scores, [0.2, 0.5, 0.8, 1.0])
    a = certify_thresholds(scores, failure, thr, alpha=0.2, delta=0.05, min_accept=5)
    b = make_deff_certifier(1.0)(scores, failure, thr, alpha=0.2, delta=0.05, min_accept=5)
    assert a.threshold == b.threshold and np.isclose(a.upper_risk_bound, b.upper_risk_bound)
    c = make_deff_certifier(2.0)(scores, failure, thr, alpha=0.2, delta=0.05, min_accept=5)
    assert c.upper_risk_bound >= b.upper_risk_bound


def test_logo_records_unevaluable_generators():
    rng = np.random.default_rng(5)
    splits = ["assurance_train", "risk_cal", "gate_cal", "test"]
    e = {s: {g: rng.normal(size=(60, 6)) for g in "ab"} for s in splits}
    e["risk_cal"]["b"] = np.empty((0, 6))
    y = {s: {g: e[s][g][:, 0] > 0 for g in "ab"} for s in splits}
    res = leave_one_generator_out(evidence=e, actionable=y, alpha=0.3, delta=0.1, seed=1, min_accept=2)
    status = {r.held_out_generator: r.status for r in res}
    assert status["b"].startswith("skipped") and len(res) == 2


def test_mc_reproduction_check_separates_order_ambiguous_candidates():
    from saa_xai.revision.mc_study import reproduction_check
    keys = dict(dataset="d", model="m", seed=1, split="test")
    merged = pd.DataFrame([
        {**keys, "generator": "nearest_positive", "instance_id": "test:1", "actionable": True, "label_128_rerun": True,
         "success_probability": 0.9, "s_128_rerun": 0.9, "implementation_robustness": 0.5, "ir_32_rerun": 0.5},
        {**keys, "generator": "causal_moea_reference", "instance_id": "test:2", "actionable": True, "label_128_rerun": False,
         "success_probability": 0.85, "s_128_rerun": 0.75, "implementation_robustness": 0.4, "ir_32_rerun": 0.4},
        {**keys, "generator": "causal_moea_reference", "instance_id": "test:3", "actionable": False, "label_128_rerun": False,
         "success_probability": 0.2, "s_128_rerun": 0.2, "implementation_robustness": 0.1, "ir_32_rerun": 0.1},
    ])
    sizes = merged[["dataset", "model", "seed", "split", "generator", "instance_id"]].assign(n_intervened=[3, 2, 1])
    rep = reproduction_check(merged, sizes)
    assert rep["candidates_checked"] == 2 and rep["label_mismatches"] == 0 and rep["s_max_abs_diff"] == 0.0
    assert rep["order_ambiguous_candidates"] == 1 and rep["order_ambiguous_label_mismatches"] == 1
    assert rep["order_ambiguous_s_max_abs_diff"] == pytest.approx(0.1)
    replay = sizes.iloc[[1]][["dataset", "model", "seed", "split", "generator", "instance_id"]].assign(reproduced=[True], orders_tried=[2])
    assert reproduction_check(merged, sizes, replay)["order_ambiguous_unreproduced"] == 0
    assert reproduction_check(merged, sizes, replay.assign(reproduced=[False]))["order_ambiguous_unreproduced"] == 1


def test_moea_labels_are_reproduced_after_restoring_key_order(smoke_run):
    """Every persisted MOEA label with >=2 intervened features is reproduced exactly by
    some insertion order of its (sorted-on-disk) intervention."""
    from saa_xai.revision.data import RunData
    from saa_xai.revision.mc_study import ORDER_DEPENDENT_GENERATORS, _KEYS, _intervention_sizes, _replay_order_ambiguous
    cfg, root = smoke_run
    cand = RunData(root).candidates
    sizes = _intervention_sizes(root, sorted(cand.dataset.unique()), sorted(cand.model.unique()), sorted(cand.seed.unique()))
    amb = cand.merge(sizes, on=_KEYS, how="inner")
    amb = amb.loc[amb.generator.isin(ORDER_DEPENDENT_GENERATORS) & (amb.n_intervened >= 2), _KEYS + ["success_probability", "actionable"]]
    replay = _replay_order_ambiguous(root, cfg.path, "cpu", amb)
    assert len(replay) == len(amb)
    assert replay["reproduced"].all()
