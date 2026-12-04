"""Analyses that need v0.4.0 artifacts (supervised comparators, ReachML matrix, gate-cal scaling, MC study)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..metrics import actionability_aurc
from .common import COLORS, MUTED, Ctx, cluster_bootstrap_macro, macro_value, save_figure, setup_matplotlib
from .data import ALPHAS, ORIGINAL_COMPARATORS, PRIMARY, RunData, method_label, scope_of
from .tables import alpha_label, dec, integer, pct, write_tabular

REACH = "reachml_responsiveness_official"
AGG = ("max", "mean", "min", "wmean", "noisyor", "product")
AGG_NAME = {"max": "Max", "mean": "Mean", "min": "Min", "wmean": "Wmean", "noisyor": "Noisyor", "product": "Product"}


def _alpha(frame, a):
    return frame[np.isclose(frame["alpha"].astype(float), a)]


def _agg_method(agg: str) -> str:
    return REACH if agg == "max" else f"reachml_agg_{agg}"


def supervised(ctx: Ctx) -> bool:
    base = ctx.run.baseline
    if not base.method.astype(str).str.startswith("sup__").any():
        return False
    keys = ctx.keys("A05_supervised")
    prim = base[base.scope == "Primary"]
    aurc = prim[np.isclose(prim.alpha, prim.alpha.min())]
    def m_aurc(m):
        return macro_value(aurc[aurc.method == m], "aurc")
    def m_cov(m, a):
        return macro_value(_alpha(prim[prim.method == m], a), "coverage")
    rows = []
    for c in ORIGINAL_COMPARATORS:
        rows.append({"comparator": c, "aurc_unsup": m_aurc(c), "aurc_sup": m_aurc(f"sup__{c}"), "cov15_unsup": m_cov(c, 0.15), "cov15_sup": m_cov(f"sup__{c}", 0.15), "cov05_sup": m_cov(f"sup__{c}", 0.05)})
    for c in ("sup__all_comparators", "sup__saa_plus_all"):
        rows.append({"comparator": c, "aurc_unsup": np.nan, "aurc_sup": m_aurc(c), "cov15_unsup": np.nan, "cov15_sup": m_cov(c, 0.15), "cov05_sup": m_cov(c, 0.05)})
    rows.append({"comparator": "SAA", "aurc_unsup": np.nan, "aurc_sup": m_aurc("SAA"), "cov15_unsup": np.nan, "cov15_sup": m_cov("SAA", 0.15), "cov05_sup": m_cov("SAA", 0.05)})
    t = pd.DataFrame(rows)
    t.to_csv(ctx.csv("supervised_summary.csv"), index=False)
    keys.add("ResAurcSupReachPrimary", m_aurc(f"sup__{REACH}"), "dec4")
    keys.add("ResCovSupReachAlphaFifteen", m_cov(f"sup__{REACH}", 0.15), "pct3")
    keys.add("ResCovSupReachAlphaFive", m_cov(f"sup__{REACH}", 0.05), "pct3")
    keys.add("ResAurcSupAllPrimary", m_aurc("sup__all_comparators"), "dec4")
    keys.add("ResCovSupAllAlphaFifteen", m_cov("sup__all_comparators", 0.15), "pct3")
    keys.add("ResCovSupAllAlphaFive", m_cov("sup__all_comparators", 0.05), "pct3")
    keys.add("ResAurcSupSaaPlusAllPrimary", m_aurc("sup__saa_plus_all"), "dec4")
    keys.add("ResCovSupSaaPlusAllAlphaFifteen", m_cov("sup__saa_plus_all", 0.15), "pct3")
    single = t[t.comparator.isin(ORIGINAL_COMPARATORS)].dropna(subset=["aurc_sup"])
    best = single.loc[single.aurc_sup.idxmin()] if len(single) else None
    keys.add("ResAurcBestSupPrimary", best.aurc_sup if best is not None else np.nan, "dec4")
    keys.add("ResBestSupName", method_label(best.comparator) if best is not None else "n/a", "text")
    keys.add("ResAurcSaaMinusSupReach", m_aurc(f"sup__{REACH}") - m_aurc("SAA"), "dec4")
    ctx.save_keys(keys)
    body = [[method_label(r.comparator), dec(r.aurc_unsup), dec(r.aurc_sup), pct(r.cov15_unsup), pct(r.cov15_sup), pct(r.cov05_sup)] for r in t.itertuples()]
    write_tabular(ctx.table("rev_supervised.tex"), "lrrrrr", ["Comparator score", "AURC", "AURC sup.", r"Cov.\ $0.15$", r"Sup.\ $0.15$", r"Sup.\ $0.05$"], body,
                  midrules_after=[len(ORIGINAL_COMPARATORS) - 1], notes="known-SCM macro; sup. = same SAA pipeline with the comparator score(s) as covariates")
    return True


def reachml_aggregation(ctx: Ctx) -> bool:
    base = ctx.run.baseline
    if not base.method.astype(str).str.startswith("reachml_agg_").any():
        return False
    keys = ctx.keys("A06_reachml_aggregation")
    prim = base[base.scope == "Primary"]
    aurc_rows = prim[np.isclose(prim.alpha, prim.alpha.min())]
    rows = []
    for agg in AGG:
        m = _agg_method(agg)
        rows.append({"aggregation": agg, "aurc": macro_value(aurc_rows[aurc_rows.method == m], "aurc"), "cov15": macro_value(_alpha(prim[prim.method == m], .15), "coverage"),
                     "sup_aurc": macro_value(aurc_rows[aurc_rows.method == f"sup__{m}"], "aurc"), "sup_cov15": macro_value(_alpha(prim[prim.method == f"sup__{m}"], .15), "coverage")})
    t = pd.DataFrame(rows)
    t.to_csv(ctx.csv("reachml_aggregation.csv"), index=False)
    for r in t.itertuples():
        keys.add(f"ResAurcReachAgg{AGG_NAME[r.aggregation]}", r.aurc, "dec4")
        keys.add(f"ResCovReachAgg{AGG_NAME[r.aggregation]}AlphaFifteen", r.cov15, "pct3")
    keys.add("ResReachAggAurcRange", float(t.aurc.max() - t.aurc.min()), "dec4")
    # Stratification by the number of directly acted features (R1.6).
    resp = ctx.run.read("reachml_responsiveness.csv", usecols=["dataset", "model", "seed", "split", "generator", "instance_id", "n_changed"])
    sc = ctx.scores()
    test = sc[sc.split == "test"].merge(resp, on=["dataset", "model", "seed", "split", "generator", "instance_id"], how="left")
    test["stratum"] = np.where(test.n_changed >= 3, "3+", test.n_changed.fillna(0).astype(int).astype(str))
    share = test[test.dataset.isin(PRIMARY)].groupby("stratum").size() / test.dataset.isin(PRIMARY).sum()
    all_share = sc[sc.dataset.isin(PRIMARY)].merge(resp, on=["dataset", "model", "seed", "split", "generator", "instance_id"], how="left")
    multi = float((all_share.n_changed > 1).mean())
    keys.add("ResReachMultiFeatureFraction", multi, "pct3")
    keys.add("ResReachShareOneFeature", float(share.get("1", 0.0)), "pct3")
    keys.add("ResReachShareTwoFeatures", float(share.get("2", 0.0)), "pct3")
    keys.add("ResReachShareThreePlusFeatures", float(share.get("3+", 0.0)), "pct3")
    srows = []
    cols = {agg: _agg_method(agg) for agg in AGG}
    for (dataset, model, seed, generator, stratum), g in test.groupby(["dataset", "model", "seed", "generator", "stratum"]):
        y = g.actionable.to_numpy(bool)
        rec = {"dataset": dataset, "model": model, "seed": seed, "generator": generator, "stratum": stratum, "n": len(g), "failure_rate": float(np.mean(~y))}
        for agg, col in cols.items():
            rec[f"aurc_{agg}"] = actionability_aurc(g[col].to_numpy(float), y) if col in g else np.nan
        rec["aurc_SAA"] = actionability_aurc(g.saa.to_numpy(float), y)
        srows.append(rec)
    strat = pd.DataFrame(srows)
    strat.to_csv(ctx.csv("reachml_by_nfeatures.csv"), index=False)
    ctx.save_keys(keys)
    sp = strat[strat.dataset.isin(PRIMARY)]
    body = []
    for stratum in ("0", "1", "2", "3+"):
        g = sp[sp.stratum == stratum]
        if g.empty:
            continue
        body.append([stratum, pct(share.get(stratum, 0.0)), pct(macro_value(g, "failure_rate"))] + [dec(macro_value(g, f"aurc_{a}")) for a in ("max", "mean", "min", "noisyor")] + [dec(macro_value(g, "aurc_SAA"))])
    write_tabular(ctx.table("rev_reachml_by_nfeatures.tex"), "lrrrrrrr", ["$|C|$", "\\% cand.", "Fail.", "max", "mean", "min", "noisy-or", "SAA-XAI"], body,
                  notes="known-SCM test candidates stratified by number of directly acted features; AURC within stratum, macro")
    body = [[agg if agg != "noisyor" else "noisy-or", dec(r.aurc), pct(r.cov15), dec(r.sup_aurc), pct(r.sup_cov15)] for agg, r in zip(AGG, t.itertuples())]
    write_tabular(ctx.table("rev_reachml_aggregation.tex"), "lrrrr", ["Aggregation", "AURC", r"Cov.\ $0.15$", "Sup.\\ AURC", r"Sup.\ cov.\ $0.15$"], body,
                  notes="score = 1 - agg(r_j : j in changed features); 1 if none; known-SCM macro")
    return True


def gatecal_scaling(ctx: Ctx, scaling_root: Path) -> bool:
    run = RunData(scaling_root)
    if not run.has("gatecal_scaling_results.csv"):
        return False
    keys = ctx.keys("A11_gatecal_scaling")
    gs = run.read("gatecal_scaling_results.csv")
    gs = gs[gs.dataset.isin(PRIMARY)]
    rows = []
    for (method, cap, a), g in gs.groupby(["method", "gate_cal_cap", "alpha"]):
        if method not in ("SAA", REACH, f"sup__{REACH}", "predictive_uncertainty"):
            continue
        p, lo, hi = cluster_bootstrap_macro(g, "coverage", B=ctx.bootstrap, seed=ctx.seed)
        rows.append({"method": method, "gate_cal_cap": int(cap), "alpha": a, "coverage": p, "ci_low": lo, "ci_high": hi, "narr": macro_value(g, "narr"),
                     "certified_fraction": float(g.threshold.notna().mean()), "test_release_fraction": float((g.coverage > 0).mean()), "mean_gate_cal_n": g.gate_cal_n.mean()})
    t = pd.DataFrame(rows)
    t.to_csv(ctx.csv("gatecal_scaling_summary.csv"), index=False)
    def v(method, cap, a, col="coverage"):
        r = t[(t.method == method) & (t.gate_cal_cap == cap) & np.isclose(t.alpha, a)]
        return float(r[col].iloc[0]) if len(r) else np.nan
    for cap, name in ((100, "Hundred"), (250, "TwoFifty"), (450, "FourFifty")):
        keys.add(f"ResCovSaaGc{name}AlphaFive", v("SAA", cap, 0.05), "pct3")
        keys.add(f"ResCovSaaGc{name}AlphaFifteen", v("SAA", cap, 0.15), "pct3")
    keys.add("ResCovReachGcFourFiftyAlphaFive", v(REACH, 450, 0.05), "pct3")
    keys.add("ResCovReachGcFourFiftyAlphaFifteen", v(REACH, 450, 0.15), "pct3")
    keys.add("ResNarrSaaGcFourFiftyAlphaFive", v("SAA", 450, 0.05, "narr"), "pct3")
    keys.add("ResGcScalingCertFractionAlphaFive", v("SAA", 450, 0.05, "certified_fraction"), "pct3", note="families with a threshold certified (selected) on gate-cal, n=450")
    keys.add("ResGcScalingTestReleaseFractionAlphaFive", v("SAA", 450, 0.05, "test_release_fraction"), "pct3", note="families releasing at least one test candidate, n=450")
    keys.add("ResGcScalingCertFractionAlphaFifteen", v("SAA", 450, 0.15, "certified_fraction"), "pct3")
    ctx.save_keys(keys)
    body = []
    for a in ALPHAS:
        for cap in sorted(t.gate_cal_cap.unique()):
            body.append([alpha_label(a), integer(cap), pct(v("SAA", cap, a)), pct(v(REACH, cap, a)), pct(v(f"sup__{REACH}", cap, a)), pct(v("SAA", cap, a, "narr"))])
    write_tabular(ctx.table("rev_gatecal_scaling.tex"), "lrrrrr", [r"$\alpha$", "Gate-cal.\\ instances", "SAA-XAI", "ReachML-based resp.", "Sup.: ReachML-based resp.", "SAA-XAI NARR"], body,
                  notes="exploratory; known-SCM macro test coverage (%); only the gate-cal cap varies (nested prefixes of one gate-cal pool)")
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(3.36, 1.9), sharey=False, layout="constrained")
    palette = {"SAA": (COLORS["SAA"], method_label("SAA"), "o"), REACH: (COLORS[REACH], method_label(REACH), "s"),
               f"sup__{REACH}": (COLORS[f"sup__{REACH}"], method_label(f"sup__{REACH}"), "^")}
    caps = sorted(t.gate_cal_cap.unique())
    dodge = 0.045 * (max(caps) - min(caps) if len(caps) > 1 else 1.0)  # horizontal offset between methods, so that equal values stay visible
    for ax, a in zip(axes, (0.05, 0.15)):
        for k, (m, (color, label, marker)) in enumerate(palette.items()):
            s = t[(t.method == m) & np.isclose(t.alpha, a)].sort_values("gate_cal_cap")
            if s.empty:
                continue
            ax.errorbar(s.gate_cal_cap + (k - 1) * dodge, 100 * s.coverage, yerr=[100 * (s.coverage - s.ci_low).clip(lower=0), 100 * (s.ci_high - s.coverage).clip(lower=0)],
                        marker=marker, ms=3, capsize=1.5, lw=1.2, color=color, label=label, ls="--" if m == f"sup__{REACH}" else "-")
        ax.set_title(rf"$\alpha = {alpha_label(a)}$")
        ax.set_xticks(caps)
        ax.margins(y=0.06)  # small margin below zero, so that markers at zero coverage are drawn in full
        ax.grid(axis="y")
    axes[0].set_ylabel("Macro test coverage (%)")
    fig.supxlabel("Gate-calibration instances per generator", fontsize=7.5)
    h, l = axes[0].get_legend_handles_labels()
    h, l = [h[i] for i in (0, 2, 1)], [l[i] for i in (0, 2, 1)]  # column-wise fill: row 1 SAA-XAI | ReachML, row 2 Sup.
    fig.legend(h, l, loc="outside upper center", ncol=2)
    save_figure(fig, ctx.figure("rev_gatecal_scaling.pdf"))
    plt.close(fig)
    return True


def mc_stability(ctx: Ctx, mc_root: Path) -> bool:
    mc_root = Path(mc_root)
    agree = mc_root / "csv" / "mc_agreement.csv"
    certp = mc_root / "csv" / "mc_certification.csv"
    if not agree.exists() or not certp.exists():
        return False
    keys = ctx.keys("A09_mc_stability")
    ag = pd.read_csv(agree)
    ce = pd.read_csv(certp)
    meta = json.loads((mc_root / "manifests" / "mc_manifest.json").read_text(encoding="utf-8")) if (mc_root / "manifests" / "mc_manifest.json").exists() else {}
    keys.add("ResMcBlocks", meta.get("blocks", np.nan), "int")
    keys.add("ResMcCandidates", meta.get("candidates", np.nan), "int")
    get = lambda variant, col: float(ag.loc[ag.variant == variant, col].iloc[0]) if (ag.variant == variant).any() else np.nan
    keys.add("ResAgreeFiveTwelve", get("oracle_512", "agreement"), "pct3")
    keys.add("ResAgreeTenTwentyFour", get("oracle_1024", "agreement"), "pct3")
    keys.add("ResKappaFiveTwelve", get("oracle_512", "kappa"), "dec4")
    keys.add("ResKappaTenTwentyFour", get("oracle_1024", "kappa"), "dec4")
    keys.add("ResIrCorrThirtyTwoVsOneTwentyEight", get("ir_128", "ir_correlation"), "dec4")
    keys.add("ResFailRateNoiseHalf", get("noise_x0.5", "failure_rate"), "pct3")
    keys.add("ResFailRateNoiseBase", get("base_128", "failure_rate"), "pct3")
    keys.add("ResFailRateNoiseOneHalf", get("noise_x1.5", "failure_rate"), "pct3")
    cp = ce[ce.dataset.isin(PRIMARY)]
    cv = lambda variant, a, col="coverage": macro_value(cp[(cp.variant == variant) & np.isclose(cp.alpha, a)], col)
    keys.add("ResCovMcBaseAlphaFifteen", cv("base_128", .15), "pct3")
    keys.add("ResCovMcFiveTwelveAlphaFifteen", cv("oracle_512", .15), "pct3")
    keys.add("ResCovMcTenTwentyFourAlphaFifteen", cv("oracle_1024", .15), "pct3")
    keys.add("ResCovMcIrOneTwentyEightAlphaFifteen", cv("ir_128", .15), "pct3")
    keys.add("ResCovNoiseHalfAlphaFive", cv("noise_x0.5", .05), "pct3")
    keys.add("ResCovNoiseHalfAlphaFifteen", cv("noise_x0.5", .15), "pct3")
    keys.add("ResCovNoiseOneHalfAlphaFifteen", cv("noise_x1.5", .15), "pct3")
    ctx.save_keys(keys)
    labels = {"base_128": "Base (128 label, 32 IR executions)", "oracle_512": "512 label executions", "oracle_1024": "1,024 label executions", "ir_128": "128 IR executions",
              "noise_x0.5": "Execution noise $\\times0.5$", "noise_x1.5": "Execution noise $\\times1.5$"}
    body = []
    for v, lab in labels.items():
        if not (ag.variant == v).any():
            continue
        body.append([lab, pct(get(v, "agreement")), dec(get(v, "kappa")), pct(get(v, "failure_rate")), pct(cv(v, .05)), pct(cv(v, .15)), pct(cv(v, .15, "narr"))])
    write_tabular(ctx.table("rev_mc_stability.tex"), "lrrrrrr", ["Variant", "Agree.", r"Cohen's $\kappa$", "Fail.", r"Cov.\ $0.05$", r"Cov.\ $0.15$", r"NARR $0.15$"], body,
                  notes="stratified subsample of known-SCM blocks; agreement/kappa vs the 128-execution protocol label; Fail. = failure rate of all roles pooled; full pipeline refitted per variant")
    return True
