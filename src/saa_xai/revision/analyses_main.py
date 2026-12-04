"""Main results, statistics, calibration, shift, LOGO, runtime, heterogeneity, matched coverage."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..calibration import brier_score, expected_calibration_error
from ..inference import posthoc_families
from ..metrics import risk_coverage_curve
from .common import COLORS, MUTED, Ctx, cluster_bootstrap_macro, family_test_counts, macro_value, save_figure, setup_matplotlib
from .data import ALPHAS, GENERATOR_LABEL, GENERATOR_SHORT, MODEL_LABEL, ORIGINAL_COMPARATORS, PRIMARY, domain_display, method_label, scope_of
from .tables import alpha_label, dec, integer, pct, write_tabular

REACH = "reachml_responsiveness_official"
ALPHA_NAME = {0.05: "AlphaFive", 0.075: "AlphaSevenHalf", 0.1: "AlphaTen", 0.15: "AlphaFifteen"}


def _alpha(frame, a):
    return frame[np.isclose(frame["alpha"].astype(float), a)]


def _aurc_rows(frame):
    # AURC is alpha independent: keep one alpha row per unit.
    return _alpha(frame, float(frame["alpha"].min()))


def main_results(ctx: Ctx) -> None:
    run = ctx.run
    base = run.baseline
    keys = ctx.keys("A02_main_results")
    counts = family_test_counts(run)
    base = base.merge(counts, on=["dataset", "model", "seed", "generator"], how="left")
    base["released"] = base["coverage"] * base["n_test"]
    base["failures"] = base["narr"] * base["released"]
    rows = []
    methods = ["SAA", *[m for m in ORIGINAL_COMPARATORS if m in set(base["method"])], "no_gate"]
    for scope in ("Primary", "Proxy"):
        sb = base[base["scope"] == scope]
        for method in methods:
            mb = sb[sb["method"] == method]
            if mb.empty:
                continue
            row = {"scope": scope, "method": method, "aurc": macro_value(_aurc_rows(mb), "aurc")}
            for a in ALPHAS:
                ab = _alpha(mb, a)
                row[f"coverage_{a}"] = macro_value(ab, "coverage")
                row[f"useful_coverage_{a}"] = macro_value(ab, "useful_coverage")
                row[f"narr_{a}"] = macro_value(ab, "narr")
                rel = ab["released"].sum(); n = ab["n_test"].sum()
                row[f"coverage_weighted_{a}"] = rel / n if n else float("nan")
                row[f"narr_weighted_{a}"] = ab["failures"].sum() / rel if rel else float("nan")
                row[f"families_with_release_{a}"] = int((ab["coverage"] > 0).sum())
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(ctx.csv("main_results_macro_weighted.csv"), index=False)

    def get(scope, method, col):
        r = summary[(summary.scope == scope) & (summary.method == method)]
        return float(r[col].iloc[0]) if len(r) else float("nan")

    keys.add("ResAurcSaaPrimary", get("Primary", "SAA", "aurc"), "dec4")
    keys.add("ResAurcReachPrimary", get("Primary", REACH, "aurc"), "dec4")
    keys.add("ResAurcSaaProxy", get("Proxy", "SAA", "aurc"), "dec4")
    keys.add("ResAurcReachProxy", get("Proxy", REACH, "aurc"), "dec4")
    for a, name in ALPHA_NAME.items():
        keys.add(f"ResCovSaa{name}", get("Primary", "SAA", f"coverage_{a}"), "pct3")
        keys.add(f"ResCovReach{name}", get("Primary", REACH, f"coverage_{a}"), "pct3")
    keys.add("ResCovSaaProxyAlphaFifteen", get("Proxy", "SAA", "coverage_0.15"), "pct3")
    keys.add("ResCovReachProxyAlphaFifteen", get("Proxy", REACH, "coverage_0.15"), "pct3")
    keys.add("ResUcovSaaAlphaFifteen", get("Primary", "SAA", "useful_coverage_0.15"), "pct3")
    keys.add("ResUcovReachAlphaFifteen", get("Primary", REACH, "useful_coverage_0.15"), "pct3")
    keys.add("ResNarrSaaAlphaFifteen", get("Primary", "SAA", "narr_0.15"), "pct3")
    keys.add("ResNarrReachAlphaFifteen", get("Primary", REACH, "narr_0.15"), "pct3")
    # Coverage-matched random release diagnostic (pipeline.py): in each family with an SAA-XAI release, the same number
    # of test candidates is released uniformly at random; macro NARR over the same releasing families.
    rand = _alpha(base[(base.scope == "Primary") & (base.method == "random_matched_coverage_diagnostic")], 0.15)
    keys.add("ResNarrRandomMatchedAlphaFifteen", macro_value(rand, "narr"), "pct3")
    # v0.3.4 tables averaged NARR over all units where it is defined (pooled unit mean); the
    # domain-macro NARR above weights each domain equally.  Both are reported for reconciliation.
    for method, tag in (("SAA", "Saa"), (REACH, "Reach")):
        units = _alpha(base[(base.scope == "Primary") & (base.method == method)], 0.15)["narr"].dropna()
        keys.add(f"ResNarr{tag}AlphaFifteenUnitMean", float(units.mean()) if len(units) else float("nan"), "pct3",
                 note="mean over (model, seed, generator) units with release; v0.3.4 table convention")
    cs, cr = get("Primary", "SAA", "coverage_0.15"), get("Primary", REACH, "coverage_0.15")
    keys.add("ResCovRatioAlphaFifteen", cs / cr if cr else float("nan"), "ratio1")
    keys.add("ResCovSaaAlphaFifteenWeighted", get("Primary", "SAA", "coverage_weighted_0.15"), "pct3")
    keys.add("ResCovReachAlphaFifteenWeighted", get("Primary", REACH, "coverage_weighted_0.15"), "pct3")
    keys.add("ResNarrSaaAlphaFifteenWeighted", get("Primary", "SAA", "narr_weighted_0.15"), "pct3")
    keys.add("ResNarrReachAlphaFifteenWeighted", get("Primary", REACH, "narr_weighted_0.15"), "pct3")
    keys.add("ResNoGateFailPrimary", get("Primary", "no_gate", "narr_0.05"), "pct3")
    keys.add("ResNoGateFailProxy", get("Proxy", "no_gate", "narr_0.05"), "pct3")
    labels = run.labels
    keys.add("ResNumCandidates", len(labels), "int")
    keys.add("ResNumTestCandidates", int((labels["split"] == "test").sum()), "int")
    saa = base[base["method"] == "SAA"]
    keys.add("ResNumCertifiedThresholds", int(saa["has_release_region"].astype(str).str.lower().eq("true").sum()), "int")
    # Paired AURC improvement over the six primary domains.
    prim = _aurc_rows(base[(base.scope == "Primary") & base.method.isin(["SAA", REACH])])
    dom = prim.groupby(["dataset", "method"])["aurc"].mean().unstack()
    keys.add("ResAurcImprovementPrimary", float((dom[REACH] - dom["SAA"]).mean()) if REACH in dom else float("nan"), "dec4")

    for scope, fname in (("Primary", "rev_main_primary.tex"), ("Proxy", "rev_main_proxy.tex")):
        body = []
        for method in methods:
            if method == "no_gate":
                continue
            r = summary[(summary.scope == scope) & (summary.method == method)]
            if r.empty:
                continue
            r = r.iloc[0]
            body.append([method_label(method), dec(r["aurc"]), pct(r["coverage_0.05"]), pct(r["coverage_0.15"]), pct(r["useful_coverage_0.15"]), pct(r["narr_0.15"])])
        for method in ("SAA", REACH):
            r = summary[(summary.scope == scope) & (summary.method == method)]
            if len(r):
                r = r.iloc[0]
                body.append([method_label(method) + ", wtd.", "--", pct(r["coverage_weighted_0.05"]), pct(r["coverage_weighted_0.15"]), "--", pct(r["narr_weighted_0.15"])])
        write_tabular(ctx.table(fname), r"@{}l@{\hspace{2.8pt}}r@{\hspace{2.8pt}}r@{\hspace{2.8pt}}r@{\hspace{2.8pt}}r@{\hspace{2.8pt}}r@{}",
                      ["Method", "AURC", r"Cov.\ $0.05$", r"Cov.\ $0.15$", r"Useful $0.15$", r"NARR $0.15$"], body,
                      midrules_after=[len(body) - 3], notes=f"{scope}: macro over domains (%), last two rows candidate-weighted (pooled)")
    ctx.save_keys(keys)
    _budget_figure(ctx, base)


def _budget_figure(ctx: Ctx, base: pd.DataFrame) -> None:
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=False)
    rows = []
    for ax, scope in zip(axes, ("Primary", "Proxy")):
        for k, (method, marker) in enumerate((("SAA", "o"), (REACH, "s"))):
            pts = []
            for a in ALPHAS:
                sub = _alpha(base[(base.scope == scope) & (base.method == method)], a)
                p, lo, hi = cluster_bootstrap_macro(sub, "coverage", B=ctx.bootstrap, seed=ctx.seed)
                pts.append((a, p, lo, hi)); rows.append({"scope": scope, "method": method, "alpha": a, "coverage": p, "ci_low": lo, "ci_high": hi})
            arr = np.asarray(pts, float)
            if np.isnan(arr[:, 1]).all():
                continue
            dx = 0.0025 * (2 * k - 1)  # small horizontal offset between methods, so that equal values (e.g., zero coverage) stay visible
            ax.errorbar(arr[:, 0] + dx, 100 * arr[:, 1], yerr=[100 * (arr[:, 1] - arr[:, 2]), 100 * (arr[:, 3] - arr[:, 1])],
                        marker=marker, ms=3.5, capsize=1.5, lw=1.2, color=COLORS.get(method, MUTED), label=method_label(method))
        ax.set_title("Primary SCM domains (6)" if scope == "Primary" else "Proxy domains (4)")
        ax.set_xlabel(r"Risk budget $\alpha$")
        # Leading zero as in the tables (alpha_label); the 0.075 tick has no label because four labels with a leading
        # zero collide at this width (its points are still drawn at alpha = 0.075).
        ax.set_xticks(list(ALPHAS)); ax.set_xticklabels(["" if a == 0.075 else alpha_label(a) for a in ALPHAS])
        ax.grid(axis="y")
    axes[0].set_ylabel("Macro test coverage (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save_figure(fig, ctx.figure("rev_budget_coverage.pdf"))
    plt.close(fig)
    pd.DataFrame(rows).to_csv(ctx.csv("budget_coverage_ci.csv"), index=False)


def statistics_keys(ctx: Ctx) -> None:
    run = ctx.run
    keys = ctx.keys("A03_statistics")
    st = run.read("statistical_tests.csv")
    if run.has("statistical_tests_posthoc.csv"):
        ph = run.read("statistical_tests_posthoc.csv")
    else:
        ph = posthoc_families(run.baseline.drop(columns=["scope"]), primary_alpha=0.05, primary_comparator=REACH)
        ph.to_csv(ctx.csv("statistical_tests_posthoc_recomputed.csv"), index=False)
    conf = st[st.analysis_role == "confirmatory"].iloc[0]
    keys.add("ResConfWins", conf.wins, "int"); keys.add("ResConfLosses", conf.losses, "int"); keys.add("ResConfTies", conf.ties, "int")
    keys.add("ResConfMeanDelta", conf.mean_delta, "dec4"); keys.add("ResConfP", conf.p_value, "pval")

    def orow(alpha, metric):
        r = st[np.isclose(st.alpha, alpha) & (st.metric == metric) & (st.comparison == f"SAA_vs_{REACH}")]
        return r.iloc[0] if len(r) else None

    def prow(family, alpha, metric):
        r = ph[(ph.family == family) & np.isclose(ph.alpha.astype(float), alpha) & (ph.metric == metric) & (ph.comparison == f"SAA_vs_{REACH}")]
        return r.iloc[0] if len(r) else None

    a_min = float(st.alpha.min()); top = float(st.alpha.max())
    r = orow(a_min, "aurc")
    keys.add("ResAurcP", r.p_value if r is not None else math.nan, "pval")
    keys.add("ResAurcHolm", r.p_value_holm if r is not None else math.nan, "pval")
    r = prow("posthoc_reduced_vs_primary", a_min, "aurc")
    keys.add("ResAurcHolmPosthoc", r.p_value_holm if r is not None else math.nan, "pval")
    r = prow("posthoc_wide_vs_primary", a_min, "aurc")
    keys.add("ResAurcHolmPosthocWide", r.p_value_holm if r is not None else math.nan, "pval")
    r = orow(top, "coverage")
    keys.add("ResCovAlphaFifteenP", r.p_value if r is not None else math.nan, "pval")
    keys.add("ResCovAlphaFifteenHolm", r.p_value_holm if r is not None else math.nan, "pval")
    keys.add("ResCovAlphaFifteenWins", r.wins if r is not None else math.nan, "int")
    keys.add("ResCovAlphaFifteenTies", r.ties if r is not None else math.nan, "int")
    keys.add("ResCovAlphaFifteenImprovement", r.mean_delta if r is not None else math.nan, "dec4")
    r = prow("posthoc_reduced_vs_primary", top, "coverage")
    keys.add("ResCovAlphaFifteenHolmPosthoc", r.p_value_holm if r is not None else math.nan, "pval")
    r = prow("posthoc_wide_vs_primary", top, "coverage")
    keys.add("ResCovAlphaFifteenHolmPosthocWide", r.p_value_holm if r is not None else math.nan, "pval")
    r = orow(top, "useful_coverage")
    keys.add("ResUcovAlphaFifteenP", r.p_value if r is not None else math.nan, "pval")
    r = prow("posthoc_reduced_vs_primary", top, "useful_coverage")
    keys.add("ResUcovAlphaFifteenHolmPosthoc", r.p_value_holm if r is not None else math.nan, "pval")
    r = prow("posthoc_wide_vs_primary", top, "useful_coverage")
    keys.add("ResUcovAlphaFifteenHolmPosthocWide", r.p_value_holm if r is not None else math.nan, "pval")
    keys.add("ResHolmFamilySize", int((st.analysis_role == "secondary").sum()), "int")
    fam = ph.groupby("family").size()
    keys.add("ResPosthocFamilySize", int(fam.get("posthoc_reduced_vs_primary", 0)), "int")
    keys.add("ResPosthocWideFamilySize", int(fam.get("posthoc_wide_vs_primary", 0)), "int")
    sup = ph[(ph.family == "posthoc_supervised") & (ph.comparison == f"SAA_vs_sup__{REACH}") & (ph.metric == "aurc")]
    keys.add("ResSupReachAurcP", sup.p_value.iloc[0] if len(sup) else math.nan, "pval")
    keys.add("ResSupReachAurcHolm", sup.p_value_holm.iloc[0] if len(sup) else math.nan, "pval")
    keys.add("ResPosthocSupFamilySize", int(fam.get("posthoc_supervised", 0)), "int")
    ctx.save_keys(keys)
    # Table: confirmatory + key contrasts, original and post hoc Holm.
    body = [[r"Coverage $0.05$ vs.\ ReachML (confirmatory)", "--", integer(conf.n_blocks), integer(conf.n_nonzero), f"{int(conf.wins)}/{int(conf.losses)}/{int(conf.ties)}", dec(conf.mean_delta), dec(conf.p_value), "--"]]
    for label, alpha, metric in (("AURC vs.\\ ReachML", a_min, "aurc"), (r"Coverage $0.15$ vs.\ ReachML", top, "coverage"), (r"Useful cov.\ $0.15$ vs.\ ReachML", top, "useful_coverage")):
        o = orow(alpha, metric); p = prow("posthoc_reduced_vs_primary", alpha, metric); w = prow("posthoc_wide_vs_primary", alpha, metric)
        if o is None:
            continue
        body.append([label, "orig.", integer(o.n_blocks), integer(o.n_nonzero), f"{int(o.wins)}/{int(o.losses)}/{int(o.ties)}", dec(o.mean_delta), dec(o.p_value), dec(o.p_value_holm)])
        if p is not None:
            body.append(["", "reduced", "", "", "", "", "", dec(p.p_value_holm)])
        if w is not None:
            body.append(["", "wide", "", "", "", "", "", dec(w.p_value_holm)])
    write_tabular(ctx.table("rev_stats.tex"), "@{}p{2.1cm}" + r"@{\hspace{3pt}}" + r"@{\hspace{3pt}}".join("lrrrrrr") + "@{}", ["Contrast", "Family", "Pairs", r"$n_{\neq0}$", "W/L/T", "Impr.", "$p$", r"$p_{\mathrm{Holm}}$"], body,
                  notes=f"orig. = v0.3.4 family (m={int((st.analysis_role == 'secondary').sum())}); reduced and wide = post hoc families declared after review (m={int(fam.get('posthoc_reduced_vs_primary', 0))} and m={int(fam.get('posthoc_wide_vs_primary', 0))})")
    ph.to_csv(ctx.csv("statistical_tests_posthoc_used.csv"), index=False)


def calibration_shift_keys(ctx: Ctx) -> None:
    run = ctx.run
    keys = ctx.keys("A18_calibration_shift")
    pred = run.read("risk_predictions.csv", usecols=["dataset", "model", "seed", "alpha", "generator", "risk_cal_brier", "risk_cal_ece"],
                    filters={"alpha": lambda s: np.isclose(s.astype(float), float(ALPHAS[0]))})
    fit = pred.drop_duplicates(["dataset", "model", "seed"])
    fit = fit.assign(scope=fit.dataset.map(scope_of))
    for scope in ("Primary", "Proxy"):
        f = fit[fit.scope == scope]
        keys.add(f"ResBrier{scope}", macro_value(f, "risk_cal_brier"), "dec4")
        keys.add(f"ResEce{scope}", macro_value(f, "risk_cal_ece"), "dec4")
    keys.add("ResEceIris", float(fit[fit.dataset == "iris_real"]["risk_cal_ece"].mean()), "dec4")
    sc = ctx.scores()
    test = sc[sc["split"] == "test"]
    rows = []
    for (dataset, model, seed), b in test.groupby(["dataset", "model", "seed"]):
        fail = (~b["actionable"].to_numpy(bool)).astype(float)
        p = b["saa"].to_numpy(float)
        rows.append({"dataset": dataset, "model": model, "seed": seed, "brier_test": brier_score(p, fail), "ece_test": expected_calibration_error(p, fail)})
    tc = pd.DataFrame(rows)
    auc_rows = []
    for dataset, b in test.groupby("dataset"):
        fail = (~b["actionable"].to_numpy(bool)).astype(int)
        auc_rows.append({"dataset": dataset, "roc_auc": roc_auc_score(fail, b["saa"]) if 0 < fail.sum() < len(fail) else float("nan")})
    auc = pd.DataFrame(auc_rows)
    for scope in ("Primary", "Proxy"):
        t = tc[tc.dataset.map(scope_of) == scope]
        keys.add(f"ResBrierTest{scope}", macro_value(t, "brier_test"), "dec4")
        keys.add(f"ResEceTest{scope}", macro_value(t, "ece_test"), "dec4")
        a = auc[auc.dataset.map(scope_of) == scope]
        keys.add(f"ResRocAuc{scope}", float(a.roc_auc.mean()), "dec4")
    tc.to_csv(ctx.csv("calibration_test_by_block.csv"), index=False)
    auc.to_csv(ctx.csv("roc_auc_by_domain.csv"), index=False)
    shift = run.read("shift_results.csv")
    if not shift.empty:
        s = shift[(shift.method == "SAA") & shift.dataset.isin(PRIMARY) & np.isclose(shift.alpha, 0.15)]
        for mag, name in ((0.25, "Quarter"), (0.5, "Half")):
            m = s[np.isclose(s.shift_magnitude, mag)]
            keys.add(f"ResShiftCov{name}AlphaFifteen", macro_value(m, "coverage"), "pct3")
            keys.add(f"ResShiftNarr{name}AlphaFifteen", macro_value(m, "narr"), "pct3")
    # rev_shift: in-distribution vs shifted operating point of the frozen SAA rule (alpha=.15), primary SCM and proxy domains.
    base = run.baseline
    body = []
    for scope_label, primary in (("Primary SCM", True), ("Proxy", False)):
        idb = base[(base.method == "SAA") & (base.dataset.isin(PRIMARY) == primary) & np.isclose(base.alpha, 0.15)]
        body.append([scope_label, "In distribution", pct(macro_value(idb, "coverage")), pct(macro_value(idb, "narr")), pct(macro_value(idb, "useful_coverage"))])
        if not shift.empty:
            for mag in sorted(shift.shift_magnitude.unique()):
                m = shift[(shift.method == "SAA") & (shift.dataset.isin(PRIMARY) == primary) & np.isclose(shift.alpha, 0.15) & np.isclose(shift.shift_magnitude, mag)]
                body.append(["", f"Shift {mag:.2f}", pct(macro_value(m, "coverage")), pct(macro_value(m, "narr")), pct(macro_value(m, "useful_coverage"))])
    write_tabular(ctx.table("rev_shift.tex"), "llrrr", ["Domains", "Shift magnitude", r"Cov.\ $0.15$", r"NARR $0.15$", r"Useful cov.\ $0.15$"], body,
                  midrules_after=[len(body) // 2 - 1], notes="macro (%), SAA-XAI; in-distribution certificate applied to shifted candidates (no transfer guarantee)")
    # rev_calibration: fit-stage (risk-cal) vs out-of-sample (test) calibration and test ROC-AUC per domain.
    rows_cal = []
    domains = [d for d in PRIMARY if d in set(fit.dataset)] + sorted(d for d in set(fit.dataset) if d not in PRIMARY)
    for d in domains:
        f = fit[fit.dataset == d]; t = tc[tc.dataset == d]; a = auc[auc.dataset == d]
        rows_cal.append([domain_display(d), dec(f.risk_cal_brier.mean()), dec(f.risk_cal_ece.mean()),
                         dec(t.brier_test.mean()), dec(t.ece_test.mean()), dec(a.roc_auc.mean())])
    for scope in ("Primary", "Proxy"):
        f = fit[fit.scope == scope]; t = tc[tc.dataset.map(scope_of) == scope]; a = auc[auc.dataset.map(scope_of) == scope]
        if len(f):
            rows_cal.append([("Primary SCM macro" if scope == "Primary" else "Proxy macro"), dec(macro_value(f, "risk_cal_brier")), dec(macro_value(f, "risk_cal_ece")),
                             dec(macro_value(t, "brier_test")), dec(macro_value(t, "ece_test")), dec(a.roc_auc.mean())])
    write_tabular(ctx.table("rev_calibration.tex"), "lrrrrr", ["Domain", "Brier fit", "ECE fit", "Brier test", "ECE test", "ROC-AUC"], rows_cal,
                  midrules_after=[len(domains) - 1], notes="fit = risk-cal (Platt fitted there); test = held-out final test; * = real-data proxy benchmark")
    abl = run.read("ablation_results.csv")
    a15 = abl[np.isclose(abl.alpha, 0.15) & abl.dataset.isin(PRIMARY)]
    for sig, name in (("implementation_robustness", "Ir"), ("causal_consistency", "Cc"), ("individual_feasibility", "If"), ("cost_affordability", "Ca"), ("nominal_effectiveness", "Ne"), ("plausibility", "Pl")):
        keys.add(f"ResCovAblNo{name}AlphaFifteen", macro_value(a15[a15.ablation == f"no_{sig}"], "coverage"), "pct3")
    ctx.save_keys(keys)


def logo(ctx: Ctx) -> None:
    run = ctx.run
    keys = ctx.keys("A17_logo")
    cg = run.read("cross_generator_results.csv")
    if cg.empty:
        return
    cg = cg.assign(scope=cg.dataset.map(scope_of))
    # v0.4.0 records held-out generators that could not be evaluated (empty split) instead of
    # dropping them silently; they are counted and excluded from the macro averages.
    status = cg["status"].fillna("ok").astype(str) if "status" in cg else pd.Series("ok", index=cg.index)
    keys.add("ResLogoSkippedFamilies", int((status != "ok").sum()), "int", note="held-out families not evaluable (empty source/target split), all alphas")
    cg = cg[status == "ok"]
    mode = sorted(set(cg.get("transfer_mode", pd.Series(["?"])).astype(str)))
    base = run.baseline
    rows = []
    for g in sorted(cg.held_out_generator.unique()):
        sub = cg[(cg.scope == "Primary") & (cg.held_out_generator == g)]
        idb = base[(base.scope == "Primary") & (base.method == "SAA") & (base.generator == g)]
        narr_col = "narr" if "narr" in sub and sub["narr"].notna().any() else "risk"
        rows.append({"held_out_generator": g, "cov_0.1": macro_value(_alpha(sub, .1), "coverage"), "cov_0.15": macro_value(_alpha(sub, .15), "coverage"),
                     "narr_0.15": macro_value(_alpha(sub, .15), narr_col), "id_cov_0.15": macro_value(_alpha(idb, .15), "coverage"),
                     "transfer_mode": "|".join(mode)})
    t = pd.DataFrame(rows)
    t.to_csv(ctx.csv("logo_summary.csv"), index=False)
    for r in t.itertuples():
        if r.held_out_generator in GENERATOR_SHORT:
            keys.add(f"ResLogoCov{GENERATOR_SHORT[r.held_out_generator]}AlphaFifteen", getattr(r, "_3"), "pct3")
    keys.add("ResLogoZeroGenerators", int((t["cov_0.15"] <= 0).sum()), "int")
    keys.add("ResLogoCovProxyAlphaFifteen", macro_value(_alpha(cg[cg.scope == "Proxy"], .15), "coverage"), "pct3")
    ctx.save_keys(keys)
    body = [[GENERATOR_LABEL.get(r.held_out_generator, r.held_out_generator), pct(r._2), pct(r._3), pct(r._4), pct(r._5)] for r in t.itertuples()]
    write_tabular(ctx.table("rev_logo.tex"), "lrrrr", ["Held-out generator", r"Cov.\ $0.10$", r"Cov.\ $0.15$", r"NARR $0.15$", r"ID cov.\ $0.15$"], body,
                  notes="Known-SCM macro (%); transfer_mode=" + "|".join(mode))


def runtime(ctx: Ctx) -> None:
    run = ctx.run
    keys = ctx.keys("A19_runtime")
    rt = run.read("runtime_metrics.csv")
    if rt.empty:
        return
    lab = run.labels
    n_cand = lab.groupby(["dataset", "model", "seed"]).size().rename("n_candidates").reset_index()
    rt = rt.merge(n_cand, on=["dataset", "model", "seed"], how="left")
    keys.add("ResRuntimeTotalHours", rt.seconds.sum() / 3600.0, "num1")
    keys.add("ResRuntimeMedianBlockSeconds", rt.seconds.median(), "num1")
    keys.add("ResRuntimeMaxBlockSeconds", rt.seconds.max(), "num1")
    keys.add("ResRuntimeMsPerCandidate", 1000.0 * rt.seconds.sum() / max(1, rt.n_candidates.sum()), "num1")
    gate_cols = [c for c in ("seconds_evidence", "seconds_risk_fit") if c in rt]
    if gate_cols:
        keys.add("ResGateOverheadMsPerCandidate", 1000.0 * rt[gate_cols].sum().sum() / max(1, rt.n_candidates.sum()), "num2")
    else:
        keys.add("ResGateOverheadMsPerCandidate", float("nan"), "num2", note="stage timing not instrumented in this run")
    ctx.save_keys(keys)
    rt["group"] = rt.dataset.map(scope_of)
    stage_cols = [c for c in rt.columns if c.startswith("seconds_")]
    agg = rt.groupby(["group", "model"]).agg(median_s=("seconds", "median"), total_h=("seconds", lambda s: s.sum() / 3600), cand=("n_candidates", "sum"), **{c: (c, "sum") for c in stage_cols}).reset_index()
    agg["ms_per_candidate"] = 1000 * agg.total_h * 3600 / agg.cand
    agg.to_csv(ctx.csv("runtime_summary.csv"), index=False)
    body = [[("Primary SCM" if r.group == "Primary" else "Proxy"), MODEL_LABEL.get(r.model, r.model), f"{r.median_s:,.1f}", f"{r.total_h:,.1f}", f"{r.ms_per_candidate:,.1f}"] for r in agg.itertuples()]
    write_tabular(ctx.table("rev_runtime.tex"), "llrrr", ["Domains", "Predictor", "Median s/block", "Total h", "ms/cand."], body,
                  notes="sequential block wall-clock; candidates = generated recourses in the four roles other than predictor training")


def heterogeneity(ctx: Ctx) -> None:
    run = ctx.run
    base = run.baseline
    keys = ctx.keys("A13_heterogeneity")
    counts = family_test_counts(run)
    base = base.merge(counts, on=["dataset", "model", "seed", "generator"], how="left")
    base["released"] = base["coverage"] * base["n_test"]
    rows = []
    metrics = [("aurc", None), ("coverage", 0.05), ("coverage", 0.075), ("coverage", 0.1), ("coverage", 0.15), ("useful_coverage", 0.15), ("narr", 0.15), ("threshold", 0.15), ("released", 0.15)]
    for scope in ("Primary", "Proxy"):
        for method in ("SAA", REACH, f"sup__{REACH}"):
            mb = base[(base.scope == scope) & (base.method == method)]
            if mb.empty:
                continue
            # The release-all boundary is stored as the largest finite float; for
            # [0,1]-valued scores it is equivalent to the threshold 1.0.
            mb = mb.assign(threshold=np.where(mb["threshold"].astype(float) > 1e300, 1.0, mb["threshold"].astype(float)))
            for metric, a in metrics:
                sub = _aurc_rows(mb) if a is None else _alpha(mb, a)
                if metric in ("threshold", "released"):
                    sub = sub[sub["coverage"] > 0]
                p, lo, hi = cluster_bootstrap_macro(sub, metric, B=ctx.bootstrap, seed=ctx.seed)
                rows.append({"scope": scope, "method": method, "metric": metric, "alpha": a, "mean": p, "ci_low": lo, "ci_high": hi, "n_units": int(sub[metric].notna().sum())})
    ci = pd.DataFrame(rows, columns=["scope", "method", "metric", "alpha", "mean", "ci_low", "ci_high", "n_units"])
    ci.to_csv(ctx.csv("heterogeneity_ci.csv"), index=False)

    def civ(method, metric, a, col, scope="Primary"):
        r = ci[(ci.scope == scope) & (ci.method == method) & (ci.metric == metric) & ((ci.alpha.isna()) if a is None else np.isclose(ci.alpha.astype(float), a))]
        return float(r[col].iloc[0]) if len(r) else float("nan")

    keys.add("ResAurcSaaPrimaryCiLow", civ("SAA", "aurc", None, "ci_low"), "dec4")
    keys.add("ResAurcSaaPrimaryCiHigh", civ("SAA", "aurc", None, "ci_high"), "dec4")
    keys.add("ResAurcReachPrimaryCiLow", civ(REACH, "aurc", None, "ci_low"), "dec4")
    keys.add("ResAurcReachPrimaryCiHigh", civ(REACH, "aurc", None, "ci_high"), "dec4")
    keys.add("ResCovSaaAlphaFifteenCiLow", civ("SAA", "coverage", 0.15, "ci_low"), "pct3")
    keys.add("ResCovSaaAlphaFifteenCiHigh", civ("SAA", "coverage", 0.15, "ci_high"), "pct3")
    rel = _alpha(base[(base.scope == "Primary") & (base.method == "SAA")], 0.15)
    keys.add("ResReleasedMedianAlphaFifteen", float(rel.loc[rel.coverage > 0, "released"].median()) if (rel.coverage > 0).any() else float("nan"), "num1")
    # Additive decomposition of the SAA macro coverage at alpha=.15.
    s15 = _alpha(base[(base.scope == "Primary") & (base.method == "SAA")], 0.15)
    total = macro_value(s15, "coverage")
    dec_rows = []
    for dim in ("generator", "model"):
        # macro = mean_d mean_{rows} cov = sum_level mean_d (sum_{rows in level} cov / n_rows_d)
        n_d = s15.groupby("dataset").size()
        contrib = s15.groupby(["dataset", dim])["coverage"].sum().div(n_d, level="dataset").groupby(dim).sum() / s15.dataset.nunique()
        for level, value in contrib.items():
            dec_rows.append({"dimension": dim, "level": level, "contribution": value, "share": value / total if total else float("nan")})
    dec_frame = pd.DataFrame(dec_rows, columns=["dimension", "level", "contribution", "share"])
    dec_frame.to_csv(ctx.csv("heterogeneity_decomposition.csv"), index=False)
    share = lambda dim, level: float(dec_frame[(dec_frame.dimension == dim) & (dec_frame.level == level)]["share"].sum())
    keys.add("ResCovShareCareAlphaFifteen", share("generator", "care_reference"), "pct3")
    keys.add("ResCovShareCausalOracleAlphaFifteen", share("generator", "individualized_causal_oracle"), "pct3")
    keys.add("ResCovShareRandomForestAlphaFifteen", share("model", "random_forest"), "pct3")
    keys.add("ResCovShareLogisticAlphaFifteen", share("model", "logistic"), "pct3")
    keys.add("ResCovShareHistGbAlphaFifteen", share("model", "hist_gb"), "pct3")
    ctx.save_keys(keys)
    # By-generator / by-model coverage with CIs.
    by = []
    for dim in ("generator", "model"):
        for scope in ("Primary", "Proxy"):
            for method in ("SAA", REACH):
                for level, sub in _alpha(base[(base.scope == scope) & (base.method == method)], 0.15).groupby(dim):
                    p, lo, hi = cluster_bootstrap_macro(sub, "coverage", B=ctx.bootstrap, seed=ctx.seed)
                    by.append({"dimension": dim, "level": level, "scope": scope, "method": method, "coverage": p, "ci_low": lo, "ci_high": hi})
    byf = pd.DataFrame(by, columns=["dimension", "level", "scope", "method", "coverage", "ci_low", "ci_high"])
    byf[byf.dimension == "generator"].to_csv(ctx.csv("heterogeneity_by_generator.csv"), index=False)
    byf[byf.dimension == "model"].to_csv(ctx.csv("heterogeneity_by_model.csv"), index=False)
    body = []
    labels = {"aurc": "AURC", "coverage": "Cov.", "useful_coverage": "Useful cov.", "narr": "NARR", "threshold": "Sel.\\ threshold", "released": "Released $n$"}
    for metric, a in metrics:
        row = [labels[metric] + ("" if a is None else f" ${alpha_label(a)}$")]
        for method in ("SAA", REACH):
            p, lo, hi = civ(method, metric, a, "mean"), civ(method, metric, a, "ci_low"), civ(method, metric, a, "ci_high")
            if metric in ("aurc", "threshold"):
                row.append(f"{dec(p)} [{dec(lo)}, {dec(hi)}]")
            elif metric == "released":
                row.append(f"{dec(p, 1)} [{dec(lo, 1)}, {dec(hi, 1)}]")
            else:
                row.append(f"{pct(p)} [{pct(lo)}, {pct(hi)}]")
        body.append(row)
    write_tabular(ctx.table("rev_ci.tex"), "lll", ["Metric (primary SCM)", "SAA-XAI mean [95\\% CI]", "ReachML mean [95\\% CI]"], body,
                  notes="macro over 6 SCM domains; percentile CI from resampling seeds within domain; % for coverage/NARR; threshold/released over units with release")
    _generator_figure(ctx, byf)
    _aurc_distribution_figure(ctx, base)


def _generator_figure(ctx: Ctx, byf: pd.DataFrame) -> None:
    plt = setup_matplotlib()
    g = byf[byf.dimension == "generator"]
    order = ["care_reference", "individualized_causal_oracle", "icarma_objective_reproduction_2026", "causal_moea_reference", "face_reference", "nearest_positive"]
    order = [o for o in order if o in set(g.level)]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.3), sharey=True, layout="constrained")
    for ax, scope in zip(axes, ("Primary", "Proxy")):
        for k, method in enumerate(("SAA", REACH)):
            sub = g[(g.scope == scope) & (g.method == method)].set_index("level").reindex(order)
            y = np.arange(len(order)) + (-0.15 if k == 0 else 0.15)
            ax.errorbar(100 * sub.coverage, y, xerr=[100 * (sub.coverage - sub.ci_low).clip(lower=0), 100 * (sub.ci_high - sub.coverage).clip(lower=0)],
                        fmt="o" if k == 0 else "s", ms=3, capsize=1.2, lw=1.0, color=COLORS[method], label=method_label(method))
        ax.grid(axis="x")
        ax.set_title("Primary SCM domains" if scope == "Primary" else "Proxy domains")
    axes[0].set_yticks(np.arange(len(order))); axes[0].set_yticklabels([GENERATOR_LABEL[o] for o in order])
    axes[0].invert_yaxis()  # shared y axis: invert once
    fig.supxlabel(r"Macro test coverage (%) at $\alpha = 0.15$, 95% CI", fontsize=7.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=2)
    save_figure(fig, ctx.figure("rev_heterogeneity_generator.pdf"))
    plt.close(fig)


def _aurc_distribution_figure(ctx: Ctx, base: pd.DataFrame) -> None:
    plt = setup_matplotlib()
    a = _aurc_rows(base[base.method.isin(["SAA", REACH])])
    unit = a.groupby(["dataset", "method", "seed"])["aurc"].mean().reset_index()  # one value per seed (models x generators averaged)
    domains = list(PRIMARY) + sorted(d for d in unit.dataset.unique() if d not in PRIMARY)
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    pos = []
    for i, d in enumerate(domains):
        for k, m in enumerate(("SAA", REACH)):
            vals = unit[(unit.dataset == d) & (unit.method == m)]["aurc"].dropna().to_numpy()
            if vals.size == 0:
                continue
            p = i + (-0.18 if k == 0 else 0.18)
            bp = ax.boxplot(vals, positions=[p], widths=0.3, orientation="horizontal", patch_artist=True, showfliers=False, whis=(0, 100),
                            medianprops={"color": "#ffffff", "lw": 1.0}, whiskerprops={"color": COLORS[m], "lw": 0.8}, capprops={"color": COLORS[m], "lw": 0.8})
            for patch in bp["boxes"]:
                patch.set_facecolor(COLORS[m]); patch.set_edgecolor(COLORS[m])
    ax.set_yticks(range(len(domains)))
    ax.set_yticklabels([domain_display(d) for d in domains])
    ax.axhline(len(PRIMARY) - 0.5, color=MUTED, lw=0.6, ls="--")
    ax.invert_yaxis(); ax.grid(axis="x")
    ax.set_xlabel("AURC per seed (lower is better)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COLORS["SAA"], label="SAA-XAI"), Patch(color=COLORS[REACH], label="ReachML-based resp.")], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    save_figure(fig, ctx.figure("rev_distribution_aurc.pdf"))
    plt.close(fig)
    unit.to_csv(ctx.csv("aurc_by_seed.csv"), index=False)


# ---------------------------------------------------------------- matched coverage
GRID = np.linspace(0.0, 1.0, 101)


def _grid_risk(cov: np.ndarray, risk: np.ndarray, grid: np.ndarray = GRID) -> np.ndarray:
    idx = np.minimum(np.searchsorted(cov, grid, side="left"), cov.size - 1)
    out = risk[idx].astype(float)
    out[grid <= 0] = 0.0
    return out


def _curves_from_file(ctx: Ctx, methods: list[str]) -> dict:
    curves = ctx.run.read("risk_coverage.csv", usecols=["dataset", "model", "seed", "alpha", "generator", "method", "coverage", "risk"],
                          filters={"alpha": lambda s: np.isclose(s.astype(float), ALPHAS[0]), "method": methods})
    out = {}
    for key, c in curves.groupby(["dataset", "model", "seed", "generator", "method"], sort=False):
        c = c.sort_values("coverage")
        out[key] = (c.coverage.to_numpy(float), c.risk.to_numpy(float))
    return out


def _curves_from_scores(ctx: Ctx, methods: list[str]) -> dict:
    sc = ctx.scores()
    test = sc[sc.split == "test"]
    out = {}
    for key, b in test.groupby(["dataset", "model", "seed", "generator"], sort=False):
        y = b.actionable.to_numpy(bool)
        for m in methods:
            col = "saa" if m == "SAA" else m
            if col not in b:
                continue
            cov, risk = risk_coverage_curve(b[col].to_numpy(float), y)
            out[(*key, m)] = (cov, risk)
    return out


def matched_coverage(ctx: Ctx) -> None:
    run = ctx.run
    keys = ctx.keys("A14_matched_coverage")
    methods = ["SAA", REACH, "predictive_uncertainty", "execution_robustness_control"]
    use_scores = run.has("candidate_scores.csv")
    if use_scores:
        methods.append(f"sup__{REACH}")
        curves = _curves_from_scores(ctx, methods)
    else:
        curves = _curves_from_file(ctx, methods)
    base = run.baseline
    b15 = _alpha(base, 0.15)
    rows = []
    for comp in [m for m in methods if m != "SAA"]:
        for direction, src, dst in (("at_saa_coverage", "SAA", comp), ("at_comparator_coverage", comp, "SAA")):
            rel = b15[(b15.method == src) & (b15.coverage > 0)]
            for r in rel.itertuples():
                key_dst = (r.dataset, r.model, r.seed, r.generator, dst)
                if key_dst not in curves:
                    continue
                cov, risk = curves[key_dst]
                idx = min(int(np.searchsorted(cov, r.coverage - 1e-12, side="left")), cov.size - 1)
                rows.append({"comparator": comp, "direction": direction, "dataset": r.dataset, "model": r.model, "seed": r.seed, "generator": r.generator,
                             "scope": scope_of(r.dataset), "target_coverage": r.coverage, "narr_source": r.narr, "narr_other_at_matched": float(risk[idx]), "other_coverage": float(cov[idx])})
    mt = pd.DataFrame(rows)
    mt.to_csv(ctx.csv("matched_coverage.csv"), index=False)
    prim = mt[mt.scope == "Primary"] if not mt.empty else mt
    s = prim[(prim.comparator == REACH) & (prim.direction == "at_saa_coverage")] if not prim.empty else prim
    keys.add("ResMatchedFamilies", len(s), "int")
    keys.add("ResNarrSaaMatchedAlphaFifteen", macro_value(s, "narr_source") if len(s) else math.nan, "pct3")
    keys.add("ResNarrReachAtSaaCovAlphaFifteen", macro_value(s, "narr_other_at_matched") if len(s) else math.nan, "pct3")
    r2 = prim[(prim.comparator == REACH) & (prim.direction == "at_comparator_coverage")] if not prim.empty else prim
    keys.add("ResMatchedFamiliesReach", len(r2), "int")
    keys.add("ResNarrReachMatchedAlphaFifteen", macro_value(r2, "narr_source") if len(r2) else math.nan, "pct3")
    keys.add("ResNarrSaaAtReachCovAlphaFifteen", macro_value(r2, "narr_other_at_matched") if len(r2) else math.nan, "pct3")
    body = []
    for comp in [m for m in methods if m != "SAA"]:
        a = prim[(prim.comparator == comp) & (prim.direction == "at_saa_coverage")] if not prim.empty else prim
        b = prim[(prim.comparator == comp) & (prim.direction == "at_comparator_coverage")] if not prim.empty else prim
        body.append([method_label(comp), integer(len(a)), pct(macro_value(a, "narr_source")) if len(a) else "--", pct(macro_value(a, "narr_other_at_matched")) if len(a) else "--",
                     integer(len(b)), pct(macro_value(b, "narr_other_at_matched")) if len(b) else "--", pct(macro_value(b, "narr_source")) if len(b) else "--"])
    write_tabular(ctx.table("rev_matched.tex"), "lrrrrrr", ["Comparator", r"$n_{\mathrm{SAA}}$", "SAA", "Comp.", r"$n_{\mathrm{comp}}$", "SAA", "Comp."], body,
                  notes="known-SCM, alpha=.15; left: families where SAA releases, NARR of each at SAA's coverage; right: families where the comparator releases, at the comparator's coverage (macro %)")
    # Macro curves with seed-cluster CI and reference points.
    grid_rows = []
    for key, (cov, risk) in curves.items():
        if cov.size == 0 or cov[-1] < 1 - 1e-12:
            continue
        gr = _grid_risk(cov, risk)
        for c, v in zip(GRID, gr):
            grid_rows.append((key[0], key[1], key[2], key[3], key[4], c, v))
    gf = pd.DataFrame(grid_rows, columns=["dataset", "model", "seed", "generator", "method", "coverage", "risk"])
    agg_rows = []
    for (method, c), sub in gf.groupby(["method", "coverage"]):
        for scope in ("Primary", "Proxy"):
            s2 = sub[sub.dataset.map(scope_of) == scope]
            if s2.empty:
                continue
            p, lo, hi = cluster_bootstrap_macro(s2, "risk", B=min(ctx.bootstrap, 500), seed=ctx.seed)
            agg_rows.append({"scope": scope, "method": method, "coverage": c, "risk": p, "ci_low": lo, "ci_high": hi})
    agg = pd.DataFrame(agg_rows)
    agg.to_csv(ctx.csv("risk_coverage_macro_ci.csv"), index=False)

    def at(method, c, scope="Primary"):
        r = agg[(agg.scope == scope) & (agg.method == method) & np.isclose(agg.coverage, c)]
        return float(r.risk.iloc[0]) if len(r) else math.nan

    keys.add("ResNarrSaaAtOnePctCov", at("SAA", 0.01), "pct3")
    keys.add("ResNarrReachAtOnePctCov", at(REACH, 0.01), "pct3")
    keys.add("ResNarrSaaAtFivePctCov", at("SAA", 0.05), "pct3")
    keys.add("ResNarrReachAtFivePctCov", at(REACH, 0.05), "pct3")
    ctx.save_keys(keys)
    plt = setup_matplotlib()
    for scope, fname in (("Primary", "rev_risk_coverage_primary.pdf"), ("Proxy", "rev_risk_coverage_proxy.pdf")):
        fig, ax = plt.subplots(figsize=(3.5, 2.15))
        palette = {"SAA": COLORS["SAA"], REACH: COLORS[REACH], f"sup__{REACH}": COLORS[f"sup__{REACH}"], "predictive_uncertainty": COLORS["predictive_uncertainty"]}
        for m in [x for x in palette if x in set(agg.method)]:
            s2 = agg[(agg.scope == scope) & (agg.method == m) & (agg.coverage > 0)].sort_values("coverage")  # risk undefined at zero coverage
            if s2.empty:
                continue
            # the supervised ReachML curve nearly coincides with the unsupervised one: dashed, so that both stay visible
            dash = {"linestyle": (0, (3, 2))} if m == f"sup__{REACH}" else ({"linestyle": (0, (5, 1.5, 1, 1.5))} if m == "predictive_uncertainty" else {})
            ax.step(100 * s2.coverage, 100 * s2.risk, where="post", color=palette[m], label=method_label(m), lw=1.4, **dash)
            ax.fill_between(100 * s2.coverage, 100 * s2.ci_low, 100 * s2.ci_high, step="post", color=palette[m], alpha=0.15, lw=0)
        ax.set_xlabel("Test coverage (%)"); ax.set_ylabel("NARR (%)")
        ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.grid(True)
        ax.legend(loc="lower right")
        fig.tight_layout()
        save_figure(fig, ctx.figure(fname))
        plt.close(fig)


# ------------------------------------------------------------------ D3 heterogeneity of AURC / NARR
def heterogeneity_aurc(ctx: Ctx) -> None:
    """R1.10: AURC, NARR and coverage by generator and by predictor (cluster-bootstrap CIs), and the
    paired AURC improvement (ReachML - SAA) per generator/predictor to see what drives the effect."""
    base = ctx.run.baseline
    keys = ctx.keys("D3_heterogeneity_aurc")
    methods = [m for m in ("SAA", REACH, f"sup__{REACH}") if m in set(base.method)]
    aurc = _aurc_rows(base[base.method.isin(methods)])
    b15 = _alpha(base[base.method.isin(methods)], 0.15)
    unit = ["dataset", "model", "seed", "generator"]
    paired = aurc.pivot_table(index=unit, columns="method", values="aurc").reset_index()
    if REACH in paired and "SAA" in paired:
        paired["improvement"] = paired[REACH] - paired["SAA"]
    else:
        paired["improvement"] = np.nan
    rows = []
    for dim in ("generator", "model"):
        for scope in ("Primary", "Proxy"):
            for level in sorted(base[dim].unique()):
                rec = {"dimension": dim, "level": level, "scope": scope}
                for m in methods:
                    sa = aurc[(aurc.method == m) & (aurc[dim] == level) & (aurc.dataset.map(scope_of) == scope)]
                    sn = b15[(b15.method == m) & (b15[dim] == level) & (b15.dataset.map(scope_of) == scope)]
                    for metric, frame in (("aurc", sa), ("narr", sn), ("coverage", sn)):
                        p, lo, hi = cluster_bootstrap_macro(frame, metric, B=ctx.bootstrap, seed=ctx.seed)
                        rec[f"{m}_{metric}"] = p; rec[f"{m}_{metric}_lo"] = lo; rec[f"{m}_{metric}_hi"] = hi
                pi = paired[(paired[dim] == level) & (paired.dataset.map(scope_of) == scope)]
                p, lo, hi = cluster_bootstrap_macro(pi, "improvement", B=ctx.bootstrap, seed=ctx.seed)
                rec.update({"aurc_improvement": p, "aurc_improvement_lo": lo, "aurc_improvement_hi": hi})
                rows.append(rec)
    het = pd.DataFrame(rows)
    het.to_csv(ctx.csv("heterogeneity_aurc_narr.csv"), index=False)
    prim = het[het.scope == "Primary"]
    for dim, tag in (("generator", "Generator"), ("model", "Model")):
        sub = prim[prim.dimension == dim].dropna(subset=["aurc_improvement"])
        if sub.empty:
            continue
        lo_row = sub.loc[sub.aurc_improvement.idxmin()]; hi_row = sub.loc[sub.aurc_improvement.idxmax()]
        keys.add(f"ResAurcImprovementMin{tag}", lo_row.aurc_improvement, "dec4")
        keys.add(f"ResAurcImprovementMax{tag}", hi_row.aurc_improvement, "dec4")
        name = (lambda x: GENERATOR_LABEL.get(x, x)) if dim == "generator" else (lambda x: x.replace("_", " "))
        keys.add(f"ResAurcImprovementMin{tag}Name", name(lo_row.level), "text")
        keys.add(f"ResAurcImprovementMax{tag}Name", name(hi_row.level), "text")
        keys.add(f"ResAurcImprovementPositive{tag}s", int((sub.aurc_improvement_lo > 0).sum()), "int", note="levels whose 95% CI of ReachML-SAA AURC excludes 0 (favours SAA)")
        keys.add(f"ResAurcImprovementLevels{tag}s", int(len(sub)), "int")
    ctx.save_keys(keys)
    body = []
    for dim in ("generator", "model"):
        sub = prim[prim.dimension == dim]
        for _, r in sub.iterrows():
            label = GENERATOR_LABEL.get(r["level"], r["level"]) if dim == "generator" else MODEL_LABEL.get(str(r["level"]), str(r["level"]))
            body.append([label, dec(r.get("SAA_aurc", float("nan"))), dec(r.get(f"{REACH}_aurc", float("nan"))),
                         f"{dec(r['aurc_improvement'])} [{dec(r['aurc_improvement_lo'])}, {dec(r['aurc_improvement_hi'])}]",
                         pct(r.get("SAA_narr", float("nan"))), pct(r.get(f"{REACH}_narr", float("nan")))])
    write_tabular(ctx.table("rev_heterogeneity_aurc.tex"), "@{}lrrrrr@{}",
                  ["Generator / predictor", "AURC SAA-XAI", "AURC ReachML", r"$\Delta$AURC [95\% CI]", r"NARR SAA-XAI $0.15$", r"NARR ReachML $0.15$"], body,
                  midrules_after=[len(prim[prim.dimension == "generator"]) - 1],
                  notes="known-SCM macro; Delta = ReachML - SAA (positive favours SAA); CIs resample seeds within domain")
