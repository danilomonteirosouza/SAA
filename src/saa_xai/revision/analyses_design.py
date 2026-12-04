"""A priori design, overlap/reconstruction, MC label stability, oracle sensitivity, i.i.d., stage decomposition."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.metrics import roc_auc_score

from ..metrics import actionability_aurc, selective_metrics
from ..risk_control import GateCertificate, ThresholdCertificate, certify_thresholds, fixed_threshold_grid, release_mask
from ..rng import derived_seed
from .common import Ctx, cluster_bootstrap_macro, macro_value
from .data import ALPHAS, EVIDENCE, GENERATOR_LABEL, GENERATOR_SHORT, PRIMARY, SIGNAL_SHORT, scope_of
from .refit import build_family_cache, certify_cached, certify_family, evaluate_certification, fit_scores, iter_families, refit_all_blocks
from .tables import alpha_label, dec, integer, pct, write_tabular

ALPHA_NAME = {0.05: "AlphaFive", 0.075: "AlphaSevenHalf", 0.1: "AlphaTen", 0.15: "AlphaFifteen"}


# ------------------------------------------------------------------ A04 design
def zero_failure_n(alpha: float, m: int, delta: float) -> int:
    """Smallest n with 1-(delta/m)^(1/n) <= alpha (zero observed failures)."""
    return int(math.ceil(math.log(delta / m) / math.log(1.0 - alpha) - 1e-12))


def wilcoxon_exact_distribution(n: int) -> pd.DataFrame:
    counts: dict[int, int] = {}
    for signs in itertools.product((0, 1), repeat=n):
        w = sum(r for r, s in zip(range(1, n + 1), signs) if s)
        counts[w] = counts.get(w, 0) + 1
    total = 2 ** n
    rows = []
    for w in sorted(counts):
        p_ge = sum(c for ww, c in counts.items() if ww >= w) / total
        rows.append({"n_domains": n, "W_plus": w, "patterns": counts[w], "p_one_sided_ge": p_ge})
    return pd.DataFrame(rows)


def design(ctx: Ctx) -> None:
    keys = ctx.keys("A04_design")
    wil = wilcoxon_exact_distribution(6)
    wil.to_csv(ctx.csv("design_wilcoxon.csv"), index=False)
    pmin = float(wil.p_one_sided_ge.min())
    keys.add("ResMinPWilcoxon", pmin, "pval")
    # The original family size is counted from the run's statistical_tests.csv (the same count
    # as ResHolmFamilySize), so both keys stay consistent with the executed protocol.
    st = ctx.run.read("statistical_tests.csv")
    family = int((st.analysis_role == "secondary").sum()) if not st.empty and "analysis_role" in st else 0
    holm = pd.DataFrame({"family_size": np.arange(1, max(family, 1) + 1)})
    holm["min_holm_p"] = np.minimum(1.0, holm.family_size * pmin)
    holm.to_csv(ctx.csv("design_holm.csv"), index=False)
    keys.add("ResMinHolmOriginal", float(min(1.0, family * pmin)) if family else float("nan"), "pval",
             note=f"min(1, m * 2^-6) with m = {family} secondary tests counted in statistical_tests.csv")
    keys.add("ResMaxTestsHolmSignif", int(math.floor(0.05 / pmin + 1e-12)), "int", note="largest m with m * p_min <= 0.05")
    zf = []
    for delta in (0.05, 0.10):
        for a in ALPHAS:
            for m in range(1, 7):
                n = zero_failure_n(a, m, delta)
                zf.append({"delta": delta, "alpha": a, "m": m, "n_zero_failure": n, "upper_at_n": 1 - (delta / m) ** (1 / n)})
    zf = pd.DataFrame(zf)
    zf.to_csv(ctx.csv("design_zero_failure.csv"), index=False)
    for a, name in ALPHA_NAME.items():
        keys.add(f"ResZeroFailN{name}", zero_failure_n(a, 6, ctx.delta), "int")
    keys.add("ResZeroFailNAlphaFiveMOne", zero_failure_n(0.05, 1, ctx.delta), "int")
    body = []
    for a in ALPHAS:
        row = [alpha_label(a)] + [integer(zero_failure_n(a, m, 0.05)) for m in range(1, 7)] + [integer(zero_failure_n(a, 6, 0.10))]
        body.append(row)
    write_tabular(ctx.table("rev_zero_failure_grid.tex"), "lrrrrrrr", [r"$\alpha$"] + [f"$m={m}$" for m in range(1, 7)] + [r"$m=6$, $\delta=0.10$"], body,
                  notes="smallest released gate-cal n with zero failures such that the Bonferroni CP bound <= alpha; delta=.05 unless stated")
    # Generator feasibility from gate-cal labels.
    lab = ctx.run.labels
    gc = lab[lab.split == "gate_cal"]
    fam = gc.groupby(["dataset", "model", "seed", "generator"]).agg(n=("actionable", "size"), actionable=("actionable", "sum")).reset_index()
    fam["scope"] = fam.dataset.map(scope_of)
    for a in ALPHAS:
        req = zero_failure_n(a, 6, ctx.delta)
        fam[f"feasible_{a}"] = fam.actionable >= max(req, ctx.min_gate_accept)
    fam.to_csv(ctx.csv("design_generator_feasibility_families.csv"), index=False)
    rows = []
    for (scope, g), sub in fam.groupby(["scope", "generator"]):
        row = {"scope": scope, "generator": g, "families": len(sub), "actionable_rate": sub.actionable.sum() / sub.n.sum(), "mean_actionable": sub.actionable.mean(),
               "max_actionable": int(sub.actionable.max()), "mean_gate_cal_n": sub.n.mean(), "min_gate_cal_n": int(sub.n.min()), "max_gate_cal_n": int(sub.n.max())}
        for a in ALPHAS:
            row[f"feasible_fraction_{a}"] = sub[f"feasible_{a}"].mean()
        rows.append(row)
    gf = pd.DataFrame(rows)
    gf.to_csv(ctx.csv("design_generator_feasibility.csv"), index=False)
    prim = gf[gf.scope == "Primary"].set_index("generator")
    for g, short in GENERATOR_SHORT.items():
        if g in prim.index:
            keys.add(f"ResGcActRate{short}", prim.loc[g, "actionable_rate"], "pct3")
    if "care_reference" in prim.index:
        keys.add("ResGcFeasibleAlphaFiveCare", prim.loc["care_reference", "feasible_fraction_0.05"], "pct3")
    for g in ("causal_moea_reference", "face_reference", "nearest_positive", "icarma_objective_reproduction_2026"):
        if g in prim.index:
            keys.add(f"ResGcMaxActionable{GENERATOR_SHORT[g]}", prim.loc[g, "max_actionable"], "int")
    base = ctx.run.baseline
    s15 = base[(base.scope == "Primary") & (base.method == "SAA") & np.isclose(base.alpha, 0.15)]
    per_gen = s15.groupby("generator").coverage.max()
    keys.add("ResGenNeverCertifyCount", int((per_gen <= 0).sum()), "int")
    real = gf[gf.scope == "Proxy"]
    size = fam[fam.scope == "Proxy"].groupby("dataset").n.agg(["min", "max"])
    size.to_csv(ctx.csv("design_real_gatecal.csv"))
    for d, name in (("iris_real", "Iris"), ("wine_real", "Wine"), ("breast_cancer_real", "Breast"), ("diabetes_binarized_real", "Diabetes")):
        if d in size.index:
            if name != "Iris":
                keys.add(f"ResGcSize{name}Min", size.loc[d, "min"], "int")
            keys.add(f"ResGcSize{name}Max", size.loc[d, "max"], "int")
    keys.add("ResMinGateAccept", ctx.min_gate_accept, "int")
    ctx.save_keys(keys)
    body = []
    order = ["care_reference", "individualized_causal_oracle", "icarma_objective_reproduction_2026", "causal_moea_reference", "face_reference", "nearest_positive"]
    for g in order:
        if g not in prim.index:
            continue
        r = prim.loc[g]
        body.append([GENERATOR_LABEL[g], pct(r.actionable_rate, 1), dec(r.mean_actionable, 1), integer(r.max_actionable)] + [pct(r[f"feasible_fraction_{a}"], 1) for a in ALPHAS])
    write_tabular(ctx.table("rev_generator_feasibility.tex"), "lrrrrrrr", ["Generator", r"Act.\ rate", "Mean act.", "Max act.", r"$0.05$", r"$0.075$", r"$0.10$", r"$0.15$"], body,
                  notes="known-SCM gate-cal: % actionable, mean/max actionable per family (n<=100); % families with at least n_zero-failure(alpha, m=6) actionable candidates (necessary condition)")


# ------------------------------------------------------------------ A07 overlap
RULE_IR = 0.80


def _rule(frame: pd.DataFrame) -> np.ndarray:
    return ((frame.individual_feasibility >= 1 - 1e-12) & (frame.cost_affordability >= math.exp(-1) - 1e-12) & (frame.implementation_robustness >= RULE_IR - 1e-12)).to_numpy()


def _ablation_offline(ctx: Ctx, cand: pd.DataFrame, name: str, features: list[str]) -> pd.DataFrame:
    scored = refit_all_blocks(cand, features=features, out_col="_score", raw_col=None)
    res = evaluate_certification(scored, "_score", alphas=(0.05, 0.15), min_accept=ctx.min_gate_accept, delta=ctx.delta, points=ctx.threshold_points, extra={"variant": name})
    test = scored[scored.split == "test"]
    auc = []
    for d, b in test.groupby("dataset"):
        fail = (~b.actionable.to_numpy(bool)).astype(int)
        auc.append({"dataset": d, "variant": name, "auc": roc_auc_score(fail, b["_score"]) if 0 < fail.sum() < len(fail) else np.nan})
    return res, pd.DataFrame(auc)


def overlap(ctx: Ctx) -> None:
    keys = ctx.keys("A07_overlap")
    sc = ctx.scores()
    rows = []
    for scope in ("Primary", "Proxy"):
        s = sc[sc.scope == scope]
        rule = _rule(s)
        y = s.actionable.to_numpy(bool)
        rows.append({"scope": scope, "quantity": "IF==1 iff legal", "value": float(np.mean((s.individual_feasibility >= 1 - 1e-12).to_numpy() == s.legal.to_numpy(bool)))})
        rows.append({"scope": scope, "quantity": "CA>=exp(-1) iff within budget", "value": float(np.mean((s.cost_affordability >= math.exp(-1) - 1e-12).to_numpy() == s.within_budget.to_numpy(bool)))})
        rows.append({"scope": scope, "quantity": "corr(IR, s_hat)", "value": float(np.corrcoef(s.implementation_robustness, s.success_probability)[0, 1])})
        rows.append({"scope": scope, "quantity": "rule accuracy", "value": float(np.mean(rule == y))})
        rows.append({"scope": scope, "quantity": "rule sensitivity", "value": float(np.mean(rule[y])) if y.any() else np.nan})
        rows.append({"scope": scope, "quantity": "rule specificity", "value": float(np.mean(~rule[~y])) if (~y).any() else np.nan})
        rows.append({"scope": scope, "quantity": "actionable rate", "value": float(y.mean())})
    ov = pd.DataFrame(rows)
    ov.to_csv(ctx.csv("overlap_reconstruction.csv"), index=False)
    get = lambda scope, q: float(ov[(ov.scope == scope) & (ov.quantity == q)].value.iloc[0])
    keys.add("ResIfLegalAgreement", get("Primary", "IF==1 iff legal"), "pct3")
    keys.add("ResCaBudgetAgreement", get("Primary", "CA>=exp(-1) iff within budget"), "pct3")
    keys.add("ResIrSuccessCorr", get("Primary", "corr(IR, s_hat)"), "dec4")
    keys.add("ResRuleAccuracy", get("Primary", "rule accuracy"), "pct3")
    keys.add("ResRuleSensitivity", get("Primary", "rule sensitivity"), "pct3")
    keys.add("ResRuleSpecificity", get("Primary", "rule specificity"), "pct3")
    keys.add("ResRuleAccuracyProxy", get("Proxy", "rule accuracy"), "pct3")
    test = sc[sc.split == "test"]
    auc_rows = []
    for d, b in test.groupby("dataset"):
        fail = (~b.actionable.to_numpy(bool)).astype(int)
        if not 0 < fail.sum() < len(fail):
            continue
        for sig in EVIDENCE:
            auc_rows.append({"dataset": d, "signal": SIGNAL_SHORT[sig], "auc": roc_auc_score(fail, -b[sig].to_numpy(float))})
        auc_rows.append({"dataset": d, "signal": "SAA", "auc": roc_auc_score(fail, b["saa"])})
        auc_rows.append({"dataset": d, "signal": "rule", "auc": roc_auc_score(fail, (~_rule(b)).astype(float))})
    sa = pd.DataFrame(auc_rows)
    sa.to_csv(ctx.csv("overlap_signal_auc.csv"), index=False)
    pa = sa[sa.dataset.isin(PRIMARY)].groupby("signal").auc.mean()
    keys.add("ResAucSaaTestPrimary", pa.get("SAA", np.nan), "dec4")
    for short in ("IR", "IF", "CA", "CC", "PL", "NE"):
        keys.add(f"ResAucSignal{short.capitalize()}", pa.get(short, np.nan), "dec4")
    # All evidence ablations (leave-one-out, pairs, triples, single signals) refitted offline so
    # that ROC-AUC, AURC and coverage come from one consistent computation; the pipeline's own
    # ablation_results.csv (abl) is used as a cross-check of the offline coverage.
    from ..pipeline import _ablation_variants
    abl = ctx.run.read("ablation_results.csv")
    variants = {name: [EVIDENCE[i] for i in idx] for name, idx in _ablation_variants()}
    results, aucs = [], []
    cand = sc
    for name, feats in variants.items():
        res, auc = _ablation_offline(ctx, cand, name, feats)
        results.append(res); aucs.append(auc)
    # Deterministic rule as a certified gate.
    rule_frame = cand.assign(_rule_score=np.where(_rule(cand), 0.0, 1.0))
    results.append(evaluate_certification(rule_frame, "_rule_score", alphas=(0.05, 0.15), min_accept=ctx.min_gate_accept, delta=ctx.delta, points=ctx.threshold_points, extra={"variant": "rule_if_ca_ir"}))
    joint = pd.concat(results, ignore_index=True)
    joint.to_csv(ctx.csv("overlap_joint_ablation.csv"), index=False)
    auc_df = pd.concat(aucs, ignore_index=True)
    auc_df.to_csv(ctx.csv("overlap_joint_ablation_auc.csv"), index=False)
    if not abl.empty:
        chk = abl.rename(columns={"ablation": "variant"})[["dataset", "model", "seed", "alpha", "generator", "variant", "coverage"]].merge(
            joint[["dataset", "model", "seed", "alpha", "generator", "variant", "coverage"]], on=["dataset", "model", "seed", "alpha", "generator", "variant"], suffixes=("_pipeline", "_offline"))
        diff = (chk.coverage_pipeline - chk.coverage_offline).abs()
        pd.DataFrame([{"families_compared": len(chk), "variants_compared": chk.variant.nunique(), "max_abs_coverage_diff": float(diff.max()) if len(diff) else np.nan}]).to_csv(
            ctx.csv("overlap_ablation_crosscheck.csv"), index=False)
        keys.add("ResAblOfflineMaxCovDiff", float(diff.max()) if len(diff) else float("nan"), "dec4", note="pipeline ablation_results vs offline refit")
    jp = joint[joint.dataset.isin(PRIMARY)]
    def jv(variant, col, a=None):
        sub = jp[jp.variant == variant]
        sub = sub[np.isclose(sub.alpha, 0.05 if a is None else a)]
        return macro_value(sub, col)
    def av(variant):
        return float(auc_df[(auc_df.variant == variant) & auc_df.dataset.isin(PRIMARY)].auc.mean())
    for variant, short in (("only_CC_PL_NE", "OnlyCcPlNe"), ("only_IF_CA_IR", "OnlyIfCaIr")):
        keys.add(f"ResAuc{short}", av(variant), "dec4")
        keys.add(f"ResAurc{short}", jv(variant, "aurc"), "dec4")
        keys.add(f"ResCov{short}AlphaFifteen", jv(variant, "coverage", 0.15), "pct3")
    keys.add("ResAurcRule", jv("rule_if_ca_ir", "aurc"), "dec4")
    keys.add("ResCovRuleAlphaFifteen", jv("rule_if_ca_ir", "coverage", 0.15), "pct3")
    keys.add("ResAurcAblFull", jv("SAA_full", "aurc"), "dec4")
    keys.add("ResAucAblFull", av("SAA_full"), "dec4")
    for sig, short in SIGNAL_SHORT.items():
        tag = short.capitalize()
        keys.add(f"ResAurcAblNo{tag}", jv(f"no_{sig}", "aurc"), "dec4")
        keys.add(f"ResAucAblNo{tag}", av(f"no_{sig}"), "dec4")
        keys.add(f"ResAurcOnly{tag}", jv(f"only_{sig}", "aurc"), "dec4")
        keys.add(f"ResAucOnly{tag}", av(f"only_{sig}"), "dec4")
        keys.add(f"ResCovOnly{tag}AlphaFifteen", jv(f"only_{sig}", "coverage", 0.15), "pct3")
    for variant, tag in (("no_IF_CA", "IfCa"), ("no_IF_IR", "IfIr"), ("no_CA_IR", "CaIr")):
        keys.add(f"ResAurcAblNo{tag}", jv(variant, "aurc"), "dec4")
        keys.add(f"ResAucAblNo{tag}", av(variant), "dec4")
        keys.add(f"ResCovAblNo{tag}AlphaFifteen", jv(variant, "coverage", 0.15), "pct3")
        keys.add(f"ResCovAblNo{tag}AlphaFive", jv(variant, "coverage", 0.05), "pct3")
    labels_v = [("SAA_full", "All six signals")]
    labels_v += [(f"no_{sig}", f"w/o {SIGNAL_SHORT[sig]}") for sig in EVIDENCE]
    labels_v += [("no_IF_CA", "w/o IF, CA"), ("no_IF_IR", "w/o IF, IR"), ("no_CA_IR", "w/o CA, IR"),
                 ("only_CC_PL_NE", "w/o IF, CA, IR (CC, PL, NE)"), ("only_IF_CA_IR", "IF, CA, IR only")]
    labels_v += [(f"only_{sig}", f"{SIGNAL_SHORT[sig]} only") for sig in EVIDENCE]
    labels_v += [("rule_if_ca_ir", r"Rule IF$\wedge$CA$\wedge$IR")]
    abl_body = []
    for v, label in labels_v:
        auc_v = av(v) if v in set(auc_df.variant) else float(pa.get("rule", np.nan))
        abl_body.append([label, dec(auc_v), dec(jv(v, "aurc")), pct(jv(v, "coverage", 0.05)), pct(jv(v, "coverage", 0.15))])
    ctx.save_keys(keys)
    body = []
    labels = [("IF $=1$ $\\Leftrightarrow$ $L(r)$ (\\%)", "IF==1 iff legal", pct), ("CA $\\ge e^{-1}$ $\\Leftrightarrow$ $B(r)$ (\\%)", "CA>=exp(-1) iff within budget", pct),
              ("corr(IR, $\\widehat s_{128}$)", "corr(IR, s_hat)", dec), ("Rule accuracy (\\%)", "rule accuracy", pct), ("Rule sensitivity (\\%)", "rule sensitivity", pct),
              ("Rule specificity (\\%)", "rule specificity", pct), ("Actionable rate (\\%)", "actionable rate", pct)]
    for label, q, f in labels:
        body.append([label, f(get("Primary", q)), f(get("Proxy", q))])
    write_tabular(ctx.table("rev_overlap.tex"), "lrr", ["Quantity", "Primary SCM", "Proxy"], body, notes="all candidates of all roles; rule = IF=1 and CA>=exp(-1) and IR>=0.80")
    write_tabular(ctx.table("rev_joint_ablation.tex"), r"@{}l@{\hspace{4pt}}rrrr@{}", ["Evidence set", "ROC-AUC", "AURC", r"Cov.\ $0.05$", r"Cov.\ $0.15$"], abl_body,
                  midrules_after=[0, 6, 9, 11, 17],
                  notes="known-SCM macro; refitted complete pipelines (risk model, Platt, thresholds, gate-cal certificate)")


# ------------------------------------------------------------------ A08 label stability
def _posterior_draws(succ_k, valid_k, n, draws, rng):
    """Joint posterior predictive of (valid count, success count) and latent (p_valid, p_success)."""
    pv = rng.beta(valid_k[:, None] + 0.5, n - valid_k[:, None] + 0.5, size=(succ_k.size, draws))
    ps = rng.beta(succ_k[:, None] + 0.5, np.maximum(valid_k - succ_k, 0)[:, None] + 0.5, size=(succ_k.size, draws))
    return pv, ps


def label_stability(ctx: Ctx, *, draws: int = 200, replicates: int = 200) -> None:
    keys = ctx.keys("A08_label_stability")
    n = ctx.oracle_samples
    sc = ctx.scores()
    rng = np.random.default_rng(ctx.seed)
    succ_k = np.rint(sc.success_probability.to_numpy(float) * n).astype(int)
    valid_k = np.rint(sc.valid_fraction.to_numpy(float) * n).astype(int)
    lb = (sc.legal.to_numpy(bool) & sc.within_budget.to_numpy(bool))
    obs = sc.actionable.to_numpy(bool)
    p_latent = np.zeros(len(sc))
    chunk = 100_000
    idx_lb = np.flatnonzero(lb)
    for start in range(0, idx_lb.size, chunk):
        ii = idx_lb[start:start + chunk]
        pv, ps = _posterior_draws(succ_k[ii], valid_k[ii], n, draws, rng)
        latent = (pv >= 0.95) & (pv * ps >= 0.80)
        p_latent[ii] = latent.mean(axis=1)
    flip = np.where(obs, 1 - p_latent, p_latent)
    se = 1.96 * math.sqrt(0.8 * 0.2 / n)
    near = lb & (np.abs(sc.success_probability.to_numpy(float) - 0.8) <= se)
    out = sc[["dataset", "model", "seed", "split", "generator", "instance_id", "actionable"]].copy()
    out["p_latent_actionable"] = p_latent; out["flip_probability"] = flip; out["near_threshold"] = near
    summary = []
    for scope in ("Primary", "Proxy"):
        m = (sc.scope == scope).to_numpy()
        summary.append({"scope": scope, "flip_prob_mean": flip[m].mean(), "uncertain_fraction": float(np.mean((p_latent[m] > 0.05) & (p_latent[m] < 0.95))),
                        "near_threshold_fraction": float(near[m].mean()), "candidates": int(m.sum())})
    sm = pd.DataFrame(summary)
    sm.to_csv(ctx.csv("label_stability_summary.csv"), index=False)
    p = sm.set_index("scope").loc["Primary"]
    keys.add("ResLabelFlipProbMean", p.flip_prob_mean, "pct3")
    keys.add("ResLabelUncertainFraction", p.uncertain_fraction, "pct3")
    keys.add("ResNearThresholdFraction", p.near_threshold_fraction, "pct3")
    # Propagation: posterior-predictive relabeling of gate-cal and test (scores fixed), recertification.
    work = sc[sc.split.isin(["risk_cal", "gate_cal", "test"])].reset_index(drop=True)
    cache = build_family_cache(work, "saa", points=ctx.threshold_points)
    wk_s = np.rint(work.success_probability.to_numpy(float) * n).astype(int)
    wk_v = np.rint(work.valid_fraction.to_numpy(float) * n).astype(int)
    wk_lb = work.legal.to_numpy(bool) & work.within_budget.to_numpy(bool)
    scope_arr = work.dataset.map(scope_of)
    rep_rows = []
    for r in range(replicates):
        pv, ps = _posterior_draws(wk_s, wk_v, n, 1, rng)
        kv = rng.binomial(n, pv[:, 0]); ks = rng.binomial(kv, ps[:, 0])
        lab = wk_lb & (kv / n >= 0.95) & (ks / n >= 0.80)
        for a in (0.05, 0.15):
            res = certify_cached(cache, lab, alpha=a, delta=ctx.delta, min_accept=ctx.min_gate_accept)
            res["scope"] = res.dataset.map(scope_of)
            for scope, g in res.groupby("scope"):
                rel = g[g.released > 0]
                rep_rows.append({"replicate": r, "scope": scope, "alpha": a, "coverage": macro_value(g, "coverage"), "narr": macro_value(g, "narr"),
                                 "violation_rate": float((rel.narr > a).mean()) if len(rel) else np.nan})
    reps = pd.DataFrame(rep_rows)
    reps.to_csv(ctx.csv("label_stability_certification.csv"), index=False)
    for a, name in ((0.15, "AlphaFifteen"), (0.05, "AlphaFive")):
        v = reps[(reps.scope == "Primary") & np.isclose(reps.alpha, a)].coverage
        keys.add(f"ResCovResampledMean{name}", v.mean(), "pct3")
        if a == 0.15:
            keys.add("ResCovResampledLowAlphaFifteen", v.quantile(0.025), "pct3")
            keys.add("ResCovResampledHighAlphaFifteen", v.quantile(0.975), "pct3")
    ctx.save_keys(keys)
    body = [["Mean label-flip probability", pct(sm.flip_prob_mean[0]), pct(sm.flip_prob_mean[1])],
            [r"Posterior $P(\mathrm{actionable})\in(0.05,0.95)$", pct(sm.uncertain_fraction[0]), pct(sm.uncertain_fraction[1])],
            [r"$|\widehat s-0.80|\le 1.96\,\mathrm{SE}$", pct(sm.near_threshold_fraction[0]), pct(sm.near_threshold_fraction[1])]]
    for a in (0.05, 0.15):
        row = [f"Cov.\\ $\\alpha={alpha_label(a)}$ under relabeling, mean [P2.5, P97.5]"]
        for scope in ("Primary", "Proxy"):
            v = reps[(reps.scope == scope) & np.isclose(reps.alpha, a)].coverage
            row.append(f"{pct(v.mean())} [{pct(v.quantile(.025))}, {pct(v.quantile(.975))}]")
        body.append(row)
    write_tabular(ctx.table("rev_label_stability.tex"), "lrr", ["Quantity (\\%)", "Primary SCM", "Proxy"], body,
                  notes=f"Jeffreys posteriors from n={n} oracle executions; {replicates} posterior-predictive relabelings of gate-cal/test with fixed SAA scores")


# ------------------------------------------------------------------ A10 sensitivity
def sensitivity(ctx: Ctx) -> None:
    keys = ctx.keys("A10_sensitivity")
    sc = ctx.scores()
    rows = []
    s_hat = sc.success_probability.to_numpy(float); v_hat = sc.valid_fraction.to_numpy(float)
    lb = sc.legal.to_numpy(bool) & sc.within_budget.to_numpy(bool)
    for s_t in (0.70, 0.80, 0.90):
        for v_t in (0.90, 0.95, 0.99):
            y = lb & (v_hat >= v_t) & (s_hat >= s_t)
            frame = sc.assign(_y=y)
            scored = refit_all_blocks(frame, label="_y", out_col="_score", raw_col=None)
            res = evaluate_certification(scored, "_score", alphas=ALPHAS, label="_y", min_accept=ctx.min_gate_accept, delta=ctx.delta, points=ctx.threshold_points)
            res["s_threshold"] = s_t; res["v_threshold"] = v_t
            fail = {scope: float(1 - y[(sc.scope == scope).to_numpy()].mean()) for scope in ("Primary", "Proxy")}
            res["failure_rate_scope"] = res.dataset.map(lambda d: fail[scope_of(d)])
            rows.append(res)
    sens = pd.concat(rows, ignore_index=True)
    sens.to_csv(ctx.csv("sensitivity_oracle_thresholds.csv"), index=False)
    sp = sens[sens.dataset.isin(PRIMARY)]
    def val(s_t, v_t, a, col="coverage"):
        return macro_value(sp[np.isclose(sp.s_threshold, s_t) & np.isclose(sp.v_threshold, v_t) & np.isclose(sp.alpha, a)], col)
    def fr(s_t, v_t):
        sub = sp[np.isclose(sp.s_threshold, s_t) & np.isclose(sp.v_threshold, v_t)]
        return float(sub.failure_rate_scope.iloc[0]) if len(sub) else np.nan
    keys.add("ResFailRateSHatSeventy", fr(0.7, 0.95), "pct3")
    keys.add("ResFailRateSHatNinety", fr(0.9, 0.95), "pct3")
    keys.add("ResCovSaaSHatSeventyAlphaFive", val(0.7, 0.95, 0.05), "pct3")
    keys.add("ResCovSaaSHatSeventyAlphaFifteen", val(0.7, 0.95, 0.15), "pct3")
    keys.add("ResCovSaaSHatNinetyAlphaFifteen", val(0.9, 0.95, 0.15), "pct3")
    keys.add("ResCovSaaVHatNinetyAlphaFifteen", val(0.8, 0.90, 0.15), "pct3")
    keys.add("ResCovSaaVHatNinetyNineAlphaFifteen", val(0.8, 0.99, 0.15), "pct3")
    body = []
    for s_t in (0.70, 0.80, 0.90):
        for v_t in (0.90, 0.95, 0.99):
            body.append([f"{s_t:.2f}", f"{v_t:.2f}", pct(fr(s_t, v_t)), dec(val(s_t, v_t, 0.05, "aurc")), pct(val(s_t, v_t, 0.05)), pct(val(s_t, v_t, 0.15))])
    write_tabular(ctx.table("rev_sens_oracle.tex"), "llrrrr", [r"$\tau_s$", r"$\tau_v$", "Fail.\\ rate", "AURC", r"Cov.\ $0.05$", r"Cov.\ $0.15$"], body,
                  notes="known-SCM macro; label relabelled offline from persisted s_hat/v_hat, full SAA pipeline refitted per block")
    # Certification parameters (original labels and scores).
    crow = []
    for delta in (0.05, 0.10):
        for ma in (10, 20, 30):
            res = evaluate_certification(sc, "saa", alphas=ALPHAS, min_accept=ma, delta=delta, points=ctx.threshold_points)
            res["delta"] = delta; res["min_accept"] = ma
            crow.append(res)
    cert = pd.concat(crow, ignore_index=True)
    cert.to_csv(ctx.csv("sensitivity_certification.csv"), index=False)
    cp = cert[cert.dataset.isin(PRIMARY)]
    def cv(delta, ma, a, col="coverage"):
        return macro_value(cp[np.isclose(cp.delta, delta) & (cp.min_accept == ma) & np.isclose(cp.alpha, a)], col)
    keys.add("ResCovSaaDeltaTenAlphaFive", cv(0.10, 20, 0.05), "pct3")
    keys.add("ResCovSaaDeltaTenAlphaFifteen", cv(0.10, 20, 0.15), "pct3")
    keys.add("ResCovSaaMinAcceptTenAlphaFifteen", cv(0.05, 10, 0.15), "pct3")
    keys.add("ResCovSaaMinAcceptThirtyAlphaFifteen", cv(0.05, 30, 0.15), "pct3")
    ctx.save_keys(keys)
    body = [[f"{d:.2f}", str(ma)] + [pct(cv(d, ma, a)) for a in ALPHAS] for d in (0.05, 0.10) for ma in (10, 20, 30)]
    write_tabular(ctx.table("rev_sens_cert.tex"), "llrrrr", [r"$\delta$", r"$n_{\min}$", r"Cov.\ $0.05$", r"$0.075$", r"$0.10$", r"$0.15$"], body,
                  notes="known-SCM macro SAA coverage (%), original labels; delta = family confidence, n_min = min_gate_accept")


# ------------------------------------------------------------------ A12 iid / dependence
def hypergeom_upper(k: int, n: int, N: int, delta: float) -> float:
    """Exact one-sided upper bound on the failure proportion K/N of a finite pool of N from a SRSWOR sample of n with k failures."""
    if n == 0:
        return 1.0
    K = np.arange(k, N - (n - k) + 1)
    cdf = hypergeom.cdf(k, N, K, n)
    ok = K[cdf > delta]
    return float(ok.max() / N) if ok.size else float(k / N)


def make_hypergeom_certifier(pool_sizes_by_threshold):
    def certifier(scores, failure, thresholds, *, alpha, delta, min_accept):
        thresholds = np.unique(np.asarray(thresholds, float))
        per = delta / thresholds.size
        rows = []
        for t in thresholds:
            rel = scores <= t
            n = int(rel.sum()); k = int(failure[rel].sum()) if n else 0
            N = int(pool_sizes_by_threshold(t)) + n
            upper = hypergeom_upper(k, n, N, per) if n else 1.0
            rows.append(ThresholdCertificate(float(t), n, int(scores.size), k, k / n if n else float("nan"), upper, n / scores.size if scores.size else 0.0, n >= min_accept and upper <= alpha))
        feasible = [r for r in rows if r.certified]
        if not feasible:
            return GateCertificate(alpha, delta, None, 0.0, 1.0, 0, int(scores.size), tuple(rows))
        best = max(feasible, key=lambda r: (r.coverage, r.threshold))
        return GateCertificate(alpha, delta, best.threshold, best.coverage, best.upper_risk_bound, best.accepted, int(scores.size), tuple(rows))
    return certifier


def iid(ctx: Ctx) -> None:
    keys = ctx.keys("A12_iid")
    run = ctx.run
    # (ii) duplicates of factual vectors within each gate-cal family.
    rec = run.read("candidate_recourses.csv", usecols=["dataset", "model", "seed", "split", "generator", "instance_id", "original"], filters={"split": ["gate_cal"]})
    dup = rec.groupby(["dataset", "model", "seed", "generator"]).agg(n=("original", "size"), unique_ids=("instance_id", "nunique"), unique_vectors=("original", "nunique")).reset_index()
    dup["duplicate_vectors"] = dup.n - dup.unique_vectors
    dup["duplicate_ids"] = dup.n - dup.unique_ids
    dup.to_csv(ctx.csv("iid_duplicates.csv"), index=False)
    keys.add("ResDupFeatureRowsGatecalMax", int(dup.duplicate_vectors.max()) if len(dup) else 0, "int")
    keys.add("ResDupFeatureRowsIris", int(dup[dup.dataset == "iris_real"].duplicate_vectors.sum()), "int")
    del rec
    # (iii) finite-population (hypergeometric) recertification; pool = gate-cal + test of the family.
    sc = ctx.scores()
    rows = []
    for (dataset, model, seed), block in sc.groupby(["dataset", "model", "seed"], sort=False):
        for generator, rc, gc, gcf, te, tey in iter_families(block, "saa"):
            pool = lambda t, te=te: int((te <= t).sum())
            for a in (0.05, 0.15):
                r = certify_family(rc, gc, gcf, te, tey, alpha=a, delta=ctx.delta, min_accept=ctx.min_gate_accept, points=ctx.threshold_points, certifier=make_hypergeom_certifier(pool))
                rows.append({"dataset": dataset, "model": model, "seed": seed, "generator": generator, "alpha": a, **r.__dict__})
    hg = pd.DataFrame(rows)
    hg.to_csv(ctx.csv("iid_finite_population.csv"), index=False)
    keys.add("ResCovHypergeomAlphaFifteen", macro_value(hg[hg.dataset.isin(PRIMARY) & np.isclose(hg.alpha, .15)], "coverage"), "pct3")
    keys.add("ResCovHypergeomAlphaFifteenProxy", macro_value(hg[~hg.dataset.isin(PRIMARY) & np.isclose(hg.alpha, .15)], "coverage"), "pct3")
    # (iv) empirical validity of released certificates on the test split.
    base = run.baseline
    counts = sc[sc.split == "test"].groupby(["dataset", "model", "seed", "generator"]).size().rename("n_test").reset_index()
    saa = base[base.method == "SAA"].merge(counts, on=["dataset", "model", "seed", "generator"])
    saa = saa[saa.coverage > 0].copy()
    saa["released"] = np.rint(saa.coverage * saa.n_test).astype(int)
    saa["viol_alpha"] = saa.narr > saa.alpha
    saa["viol_upper"] = saa.narr > saa.certified_upper_bound
    from scipy.stats import binom
    # Expected P(NARR_test > alpha) if the true conditional risk equalled the certified bound U.
    saa["expected_viol_alpha_at_U"] = binom.sf(np.floor(saa.alpha * saa.released + 1e-9), saa.released, saa.certified_upper_bound)
    saa.to_csv(ctx.csv("iid_empirical_validity.csv"), index=False)
    ev = []
    for (scope, a), g in saa.assign(scope=saa.dataset.map(scope_of)).groupby(["scope", "alpha"]):
        ev.append({"scope": scope, "alpha": a, "families_released": len(g), "viol_alpha": g.viol_alpha.mean(), "viol_upper": g.viol_upper.mean(), "expected_viol_alpha_at_U": g.expected_viol_alpha_at_U.mean()})
    evf = pd.DataFrame(ev, columns=["scope", "alpha", "families_released", "viol_alpha", "viol_upper", "expected_viol_alpha_at_U"])
    evf.to_csv(ctx.csv("iid_empirical_validity_summary.csv"), index=False)
    p15 = evf[(evf.scope == "Primary") & np.isclose(evf.alpha, 0.15)]
    keys.add("ResEmpViolAlphaFifteen", p15.viol_alpha.iloc[0] if len(p15) else np.nan, "pct3")
    keys.add("ResEmpViolUpperAlphaFifteen", p15.viol_upper.iloc[0] if len(p15) else np.nan, "pct3")
    keys.add("ResEmpViolExpectedAlphaFifteen", p15.expected_viol_alpha_at_U.iloc[0] if len(p15) else np.nan, "pct3")
    # (v) cluster bootstrap: seeds within domain, and seeds + test instances (Poisson weights).
    s15 = base[(base.method == "SAA") & np.isclose(base.alpha, 0.15) & base.dataset.isin(PRIMARY)]
    p, lo, hi = cluster_bootstrap_macro(s15, "coverage", B=ctx.bootstrap, seed=ctx.seed)
    boot = [{"cluster": "seed", "point": p, "ci_low": lo, "ci_high": hi}]
    test = sc[(sc.split == "test") & sc.dataset.isin(PRIMARY)].merge(
        s15[["dataset", "model", "seed", "generator", "threshold"]], on=["dataset", "model", "seed", "generator"], how="left")
    test["released"] = (test.saa <= test.threshold.fillna(-np.inf)).astype(float)
    rng = np.random.default_rng(ctx.seed + 1)
    seeds_by_dom = {d: np.unique(g.seed) for d, g in test.groupby("dataset")}
    draws = []
    groups = {d: {s: gg for s, gg in g.groupby("seed")} for d, g in test.groupby("dataset")}
    for b in range(min(ctx.bootstrap, 500)):
        dom_vals = []
        for d, seeds in seeds_by_dom.items():
            picks = rng.choice(seeds, size=seeds.size, replace=True)
            num = den = 0.0
            for s in picks:
                gg = groups[d][s]
                w = rng.poisson(1.0, size=len(gg))
                num += float(np.sum(w * gg.released.to_numpy())); den += float(np.sum(w))
            dom_vals.append(num / den if den else np.nan)
        draws.append(np.nanmean(dom_vals))
    boot.append({"cluster": "seed+instance", "point": p, "ci_low": float(np.quantile(draws, .025)), "ci_high": float(np.quantile(draws, .975))})
    pd.DataFrame(boot).to_csv(ctx.csv("iid_cluster_bootstrap.csv"), index=False)
    # (vi) ICC of the failure indicator across generators for the same source instance (gate-cal, known-SCM).
    gcd = sc[(sc.split == "gate_cal") & sc.dataset.isin(PRIMARY)]
    fail = (~gcd.actionable.to_numpy(bool)).astype(float)
    grp = gcd.groupby(["dataset", "model", "seed", "instance_id"]).ngroup().to_numpy()
    sizes = np.bincount(grp); sums = np.bincount(grp, weights=fail)
    means = sums / sizes; grand = fail.mean()
    k0 = (sizes.sum() - (sizes ** 2).sum() / sizes.sum()) / (sizes.size - 1)
    msb = np.sum(sizes * (means - grand) ** 2) / (sizes.size - 1)
    msw = np.sum((fail - means[grp]) ** 2) / (sizes.sum() - sizes.size)
    icc = (msb - msw) / (msb + (k0 - 1) * msw)
    keys.add("ResFailIccInstance", icc, "dec4")
    ctx.save_keys(keys)
    sb = pd.DataFrame(boot)
    body = [["Max duplicated factual vectors in a gate-calibration family", integer(dup[dup.dataset.isin(PRIMARY)].duplicate_vectors.max()), integer(dup[~dup.dataset.isin(PRIMARY)].duplicate_vectors.max())],
            ["Duplicated instance identifiers", integer(dup[dup.dataset.isin(PRIMARY)].duplicate_ids.sum()), "--"],
            [r"Cov.\ $0.15$, Clopper--Pearson (\%)", pct(macro_value(s15, "coverage")), pct(macro_value(base[(base.method == "SAA") & np.isclose(base.alpha, .15) & ~base.dataset.isin(PRIMARY)], "coverage"))],
            [r"Cov.\ $0.15$, finite-population hypergeometric (\%)", pct(macro_value(hg[hg.dataset.isin(PRIMARY) & np.isclose(hg.alpha, .15)], "coverage")), pct(macro_value(hg[~hg.dataset.isin(PRIMARY) & np.isclose(hg.alpha, .15)], "coverage"))],
            [r"Released families with NARR$_{\mathrm{test}}>\alpha$ (\%)", pct(p15.viol_alpha.iloc[0]) if len(p15) else "--", "--"],
            [r"Expected share with NARR$_{\mathrm{test}}>\alpha$ if true risk $=U$ (\%)", pct(p15.expected_viol_alpha_at_U.iloc[0]) if len(p15) else "--", "--"],
            [r"Released families with NARR$_{\mathrm{test}}>U$ (\%)", pct(p15.viol_upper.iloc[0]) if len(p15) else "--", "--"],
            [r"95\% CI cov.\ $0.15$, seed clusters (\%)", f"[{pct(sb.ci_low[0])}, {pct(sb.ci_high[0])}]", "--"],
            [r"95\% CI cov.\ $0.15$, seed+instance (\%)", f"[{pct(sb.ci_low[1])}, {pct(sb.ci_high[1])}]", "--"],
            ["ICC of failure across generators (same instance)", dec(icc), "--"]]
    write_tabular(ctx.table("rev_iid.tex"), "lrr", ["Diagnostic", "Primary SCM", "Proxy"], body, notes="alpha=0.15 unless stated; finite pool = gate-cal plus test candidates of the family")


# ------------------------------------------------------------------ R3.M1 stage decomposition
def _largest_empirical_threshold(scores, actionable, alpha):
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]; f = (~actionable[order]).astype(float)
    cum = np.cumsum(f); n = np.arange(1, s.size + 1)
    end = np.r_[s[1:] != s[:-1], True]
    ok = end & (cum / n <= alpha)
    return float(s[np.flatnonzero(ok).max()]) if ok.any() else None


def stage_decomposition(ctx: Ctx) -> None:
    keys = ctx.keys("R3M1_stage_decomposition")
    sc = ctx.scores().copy()
    sc["_signals_mean"] = 1.0 - sc[EVIDENCE].mean(axis=1)
    sc["_rule"] = np.where(_rule(sc), 0.0, 1.0)
    rows = []
    for (dataset, model, seed), block in sc.groupby(["dataset", "model", "seed"], sort=False):
        for generator, g in block.groupby("generator", sort=False):
            rc = g[g.split == "risk_cal"]; gc = g[g.split == "gate_cal"]; te = g[g.split == "test"]
            if len(rc) == 0 or len(te) == 0:
                continue
            y = te.actionable.to_numpy(bool)
            gcf = (~gc.actionable.to_numpy(bool)).astype(int)
            aurc_saa = actionability_aurc(te.saa.to_numpy(float), y)
            aurc_sig = actionability_aurc(te._signals_mean.to_numpy(float), y)
            aurc_rule = actionability_aurc(te._rule.to_numpy(float), y)
            for a in (0.05, 0.15):
                variants = {}
                variants["a_rule_direct"] = (te._rule.to_numpy() == 0.0, aurc_rule)
                r = certify_family(rc._signals_mean, gc._signals_mean, gcf, te._signals_mean, y, alpha=a, delta=ctx.delta, min_accept=ctx.min_gate_accept, points=ctx.threshold_points)
                variants["a_signals_mean_certified"] = (te._signals_mean.to_numpy() <= (r.threshold if r.certified else -np.inf), aurc_sig)
                variants["b_plugin_q_le_alpha"] = (te.saa.to_numpy() <= a, aurc_saa)
                t = _largest_empirical_threshold(rc.saa.to_numpy(float), rc.actionable.to_numpy(bool), a)
                variants["b_riskcal_empirical"] = (te.saa.to_numpy() <= (t if t is not None else -np.inf), aurc_saa)
                thresholds = fixed_threshold_grid(rc.saa.to_numpy(float), points=min(ctx.threshold_points, max(2, len(rc))))
                best = None
                gsc = gc.saa.to_numpy(float)
                for th in thresholds:
                    rel = gsc <= th
                    if rel.sum() >= 1 and gcf[rel].mean() <= a:
                        if best is None or rel.mean() > best[1] or (rel.mean() == best[1] and th > best[0]):
                            best = (th, rel.mean())
                variants["b_gatecal_empirical"] = (te.saa.to_numpy() <= (best[0] if best else -np.inf), aurc_saa)
                k = max(1, int(round(0.10 * len(te))))
                top = np.zeros(len(te), bool); top[np.argsort(te.saa.to_numpy(float), kind="mergesort")[:k]] = True
                variants["b_top10pct"] = (top, aurc_saa)
                r = certify_family(rc.saa, gc.saa, gcf, te.saa, y, alpha=a, delta=ctx.delta, min_accept=ctx.min_gate_accept, points=ctx.threshold_points)
                variants["c_saa_certified"] = (te.saa.to_numpy() <= (r.threshold if r.certified else -np.inf), aurc_saa)
                for name, (rel, aurc) in variants.items():
                    m = selective_metrics(y, rel)
                    rows.append({"dataset": dataset, "model": model, "seed": seed, "generator": generator, "alpha": a, "variant": name, "aurc": aurc,
                                 "coverage": m.actionability_coverage, "narr": m.non_actionable_recommendation_rate, "released": m.released,
                                 "violation": (m.non_actionable_recommendation_rate > a) if m.released else np.nan})
    st = pd.DataFrame(rows)
    st.to_csv(ctx.csv("stage_decomposition.csv"), index=False)
    sp = st[st.dataset.isin(PRIMARY)]
    def v(variant, a, col):
        sub = sp[(sp.variant == variant) & np.isclose(sp.alpha, a)]
        if col == "violation":
            rel = sub[sub.released > 0]
            return float(rel.violation.astype(float).mean()) if len(rel) else np.nan
        return macro_value(sub, col)
    keys.add("ResStageSignalsAurcPrimary", v("a_signals_mean_certified", 0.05, "aurc"), "dec4")
    keys.add("ResStageSignalsCovAlphaFifteen", v("a_signals_mean_certified", 0.15, "coverage"), "pct3")
    keys.add("ResStageUncertCovAlphaFive", v("b_riskcal_empirical", 0.05, "coverage"), "pct3")
    keys.add("ResStageUncertCovAlphaFifteen", v("b_riskcal_empirical", 0.15, "coverage"), "pct3")
    keys.add("ResStageUncertViolAlphaFive", v("b_riskcal_empirical", 0.05, "violation"), "pct3")
    keys.add("ResStageUncertViolAlphaFifteen", v("b_riskcal_empirical", 0.15, "violation"), "pct3")
    keys.add("ResStageFullViolAlphaFifteen", v("c_saa_certified", 0.15, "violation"), "pct3")
    keys.add("ResStageFullViolAlphaFive", v("c_saa_certified", 0.05, "violation"), "pct3")
    keys.add("ResStagePluginViolAlphaFifteen", v("b_plugin_q_le_alpha", 0.15, "violation"), "pct3")
    keys.add("ResStagePluginViolAlphaFive", v("b_plugin_q_le_alpha", 0.05, "violation"), "pct3")
    # (b3): same threshold family and gate-calibration candidates as SAA-XAI, empirical failure rate instead of the exact bound
    keys.add("ResStageGateEmpViolAlphaFive", v("b_gatecal_empirical", 0.05, "violation"), "pct3")
    keys.add("ResStageGateEmpViolAlphaFifteen", v("b_gatecal_empirical", 0.15, "violation"), "pct3")
    keys.add("ResStageRuleViolAlphaFifteen", v("a_rule_direct", 0.15, "violation"), "pct3")
    ctx.save_keys(keys)
    labels = {"a_rule_direct": "(a) Rule, no certification", "a_signals_mean_certified": "(a) Mean of signals + cert.",
              "b_plugin_q_le_alpha": r"(b) Release if $\widehat q\le\alpha$", "b_riskcal_empirical": "(b) Risk-cal empirical risk",
              "b_gatecal_empirical": "(b) Gate-cal empirical risk", "b_top10pct": "(b) Top 10\\% by $\\widehat q$", "c_saa_certified": "(c) SAA-XAI (certified)"}
    body = [[lab, dec(v(k, 0.05, "aurc")), pct(v(k, 0.05, "coverage")), pct(v(k, 0.15, "coverage")), pct(v(k, 0.05, "violation")), pct(v(k, 0.15, "violation"))] for k, lab in labels.items()]
    write_tabular(ctx.table("rev_stage_decomposition.tex"), "lrrrrr", ["Stage", "AURC", r"Cov.\ $0.05$", r"Cov.\ $0.15$", r"Viol.\ $0.05$", r"Viol.\ $0.15$"], body,
                  notes="known-SCM macro (%); Viol. = % of families with release whose test NARR exceeds alpha")


# ------------------------------------------------------------------ D2 threshold-family size
POINT_NAMES = {2: "Two", 5: "Five", 10: "Ten", 31: "ThirtyOne"}


def family_size_sensitivity(ctx: Ctx, points_grid=(2, 5, 10, 31)) -> None:
    """Recertify the SAA scores with m = points + 1 thresholds (after de-duplication) (R3 minor 2)."""
    keys = ctx.keys("D2_family_size")
    sc = ctx.scores()
    rows = []
    for pts in points_grid:
        res = evaluate_certification(sc, "saa", alphas=(0.05, 0.15), min_accept=ctx.min_gate_accept, delta=ctx.delta, points=int(pts))
        res["points"] = int(pts)
        rows.append(res)
    fs = pd.concat(rows, ignore_index=True)
    fs["scope"] = fs.dataset.map(scope_of)
    fs.to_csv(ctx.csv("sensitivity_family_size.csv"), index=False)

    def v(pts, a, col, scope="Primary"):
        return macro_value(fs[(fs.points == pts) & np.isclose(fs.alpha, a) & (fs.scope == scope)], col)

    for pts in points_grid:
        name = POINT_NAMES.get(int(pts))
        if name is None:
            continue
        keys.add(f"ResMeanFamilySizePoints{name}", float(fs[(fs.points == pts) & (fs.scope == "Primary")].family_size.mean()), "num1")
        if pts == 5:
            continue  # base case = main results
        keys.add(f"ResCovSaaPoints{name}AlphaFive", v(pts, 0.05, "coverage"), "pct3")
        keys.add(f"ResCovSaaPoints{name}AlphaFifteen", v(pts, 0.15, "coverage"), "pct3")
        keys.add(f"ResNarrSaaPoints{name}AlphaFifteen", v(pts, 0.15, "narr"), "pct3")
        keys.add(f"ResCovSaaProxyPoints{name}AlphaFifteen", v(pts, 0.15, "coverage", "Proxy"), "pct3")
    ctx.save_keys(keys)
    body = []
    for pts in points_grid:
        mm = fs[(fs.points == pts) & (fs.scope == "Primary")].family_size.mean()
        body.append([f"{pts}" + (" (base)" if pts == 5 else ""), f"{mm:.1f}", pct(v(pts, 0.05, "coverage")), pct(v(pts, 0.15, "coverage")),
                     pct(v(pts, 0.15, "narr")), pct(v(pts, 0.15, "coverage", "Proxy"))])
    write_tabular(ctx.table("rev_sens_family_size.tex"), "@{}lrrrrr@{}",
                  ["Quantiles", r"Mean $m$", r"Cov.\ $0.05$", r"Cov.\ $0.15$", r"NARR $0.15$", r"Proxy $0.15$"], body,
                  notes="SAA scores recertified with `points` risk-cal quantiles + release-all (m <= points+1 after de-duplication); macro %, known-SCM unless stated")


# ------------------------------------------------------------------ D5 dependence-aware certificate
DEFF_NAMES = {1.1: "OneTenth", 1.25: "OneQuarter", 1.5: "OneHalf", 2.0: "Two"}


def make_deff_certifier(deff: float):
    """Clopper--Pearson with effective sample size n/DEFF and failures k/DEFF (continuous Beta quantile)."""
    from scipy.stats import beta as _beta

    def certifier(scores, failure, thresholds, *, alpha, delta, min_accept):
        thresholds = np.unique(np.asarray(thresholds, float))
        per = delta / thresholds.size
        rows = []
        for t in thresholds:
            rel = scores <= t
            n = int(rel.sum()); k = int(failure[rel].sum()) if n else 0
            if n:
                ne, ke = n / deff, k / deff
                upper = 1.0 if ke >= ne else float(_beta.ppf(1 - per, ke + 1, ne - ke))
            else:
                upper = 1.0
            rows.append(ThresholdCertificate(float(t), n, int(scores.size), k, k / n if n else float("nan"), upper,
                                             n / scores.size if scores.size else 0.0, n >= min_accept and upper <= alpha))
        feasible = [r for r in rows if r.certified]
        if not feasible:
            return GateCertificate(alpha, delta, None, 0.0, 1.0, 0, int(scores.size), tuple(rows))
        best = max(feasible, key=lambda r: (r.coverage, r.threshold))
        return GateCertificate(alpha, delta, best.threshold, best.coverage, best.upper_risk_bound, best.accepted, int(scores.size), tuple(rows))
    return certifier


def _pair_corr(frame: pd.DataFrame, keys_cols: list[str], pair_col: str, value: str) -> float:
    piv = frame.pivot_table(index=keys_cols, columns=pair_col, values=value, aggfunc="first")
    cors = []
    cols = list(piv.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            sub = piv[[cols[i], cols[j]]].dropna()
            if len(sub) > 10 and sub[cols[i]].std() > 0 and sub[cols[j]].std() > 0:
                cors.append(float(np.corrcoef(sub[cols[i]], sub[cols[j]])[0, 1]))
    return float(np.mean(cors)) if cors else float("nan")


def dependence(ctx: Ctx) -> None:
    """R1.4: design-effect recertification and the dependence induced by shared data / RNG streams."""
    keys = ctx.keys("D5_dependence")
    sc = ctx.scores()
    rows = []
    for deff in (1.0, 1.1, 1.25, 1.5, 2.0):
        cert = None if deff == 1.0 else make_deff_certifier(deff)
        res = evaluate_certification(sc, "saa", alphas=(0.05, 0.15), min_accept=ctx.min_gate_accept, delta=ctx.delta,
                                     points=ctx.threshold_points, certifier=cert)
        res["deff"] = deff
        rows.append(res)
    dd = pd.concat(rows, ignore_index=True)
    dd["scope"] = dd.dataset.map(scope_of)
    dd.to_csv(ctx.csv("dependence_deff.csv"), index=False)

    def cv(deff, a, scope="Primary"):
        return macro_value(dd[np.isclose(dd.deff, deff) & np.isclose(dd.alpha, a) & (dd.scope == scope)], "coverage")

    for deff, name in DEFF_NAMES.items():
        keys.add(f"ResDeffCovAlphaFifteen{name}", cv(deff, 0.15), "pct3")
    keys.add("ResDeffCovAlphaFiveTwo", cv(2.0, 0.05), "pct3")
    # Shared-stream structure: the same (seed, role, generator, instance index) RNG stream drives
    # generation, oracle and evidence for every predictor and every domain of that seed.
    work = sc[sc.scope == "Primary"].copy()
    work["fail"] = (~work.actionable.to_numpy(bool)).astype(float)
    # Residuals within each family (dataset x predictor x seed x role x generator): the raw
    # correlation is dominated by the shared generator identity (failure rates differ by
    # generator), so dependence is measured on family-centred outcomes.
    fam_cols = ["dataset", "model", "seed", "split", "generator"]
    work["fail"] = work["fail"] - work.groupby(fam_cols)["fail"].transform("mean")
    work["success_probability"] = work["success_probability"] - work.groupby(fam_cols)["success_probability"].transform("mean")
    same_inst = ["dataset", "seed", "split", "generator", "instance_id"]
    same_stream = ["model", "seed", "split", "generator", "instance_id"]
    cross_pred_f = _pair_corr(work, same_inst, "model", "fail")
    cross_pred_s = _pair_corr(work, same_inst, "model", "success_probability")
    cross_dom_f = _pair_corr(work, same_stream, "dataset", "fail")
    cross_dom_s = _pair_corr(work, same_stream, "dataset", "success_probability")
    rng = np.random.default_rng(ctx.seed)
    shuffled = work.copy()
    shuffled["instance_id"] = shuffled.groupby(["dataset", "model", "seed", "split", "generator"]).instance_id.transform(
        lambda x: rng.permutation(x.to_numpy()))
    cross_dom_ref = _pair_corr(shuffled, same_stream, "dataset", "fail")
    gc = work[work.split == "gate_cal"]
    grp = gc.groupby(["dataset", "model", "seed", "generator"]).ngroup().to_numpy()
    f = (~gc.actionable.to_numpy(bool)).astype(float); sizes = np.bincount(grp); sums = np.bincount(grp, weights=f); means = sums / sizes; grand = f.mean()
    k0 = (sizes.sum() - (sizes ** 2).sum() / sizes.sum()) / (sizes.size - 1)
    msb = np.sum(sizes * (means - grand) ** 2) / (sizes.size - 1)
    msw = np.sum((f - means[grp]) ** 2) / (sizes.sum() - sizes.size)
    icc_family = (msb - msw) / (msb + (k0 - 1) * msw)
    keys.add("ResFailCorrCrossPredictor", cross_pred_f, "dec4", note="family-centred; same domain/seed/role/generator/instance, different predictors (shared data and RNG stream)")
    keys.add("ResSuccessCorrCrossPredictor", cross_pred_s, "dec4")
    keys.add("ResFailCorrCrossDomainStream", cross_dom_f, "dec4", note="family-centred; same seed/role/generator/instance index and predictor, different SCM domains (shared RNG stream only)")
    keys.add("ResSuccessCorrCrossDomainStream", cross_dom_s, "dec4")
    keys.add("ResFailCorrCrossDomainShuffled", cross_dom_ref, "dec4", note="reference: instance indices permuted within family")
    keys.add("ResFailIccFamily", icc_family, "dec4", note="between-family heterogeneity of gate-cal failure; families are certified separately")
    ctx.save_keys(keys)
    pd.DataFrame([{"cross_predictor_fail": cross_pred_f, "cross_predictor_success": cross_pred_s, "cross_domain_stream_fail": cross_dom_f,
                   "cross_domain_stream_success": cross_dom_s, "cross_domain_shuffled_fail": cross_dom_ref, "icc_family": icc_family}]).to_csv(
        ctx.csv("dependence_structure.csv"), index=False)
    body = [[f"DEFF {d:g}", pct(cv(d, 0.05)), pct(cv(d, 0.15)), pct(cv(d, 0.15, "Proxy"))] for d in (1.0, 1.1, 1.25, 1.5, 2.0)]
    body += [[r"\emph{Diagnostic}", r"\emph{Value}", "", ""],
             ["Resid.\\ corr.\\ failure, other predictor", dec(cross_pred_f), "", ""],
             ["Resid.\\ corr.\\ failure, other domain, same stream", dec(cross_dom_f), "", ""],
             ["Same, indices permuted (reference)", dec(cross_dom_ref), "", ""],
             ["ICC of failure between families", dec(icc_family), "", ""]]
    write_tabular(ctx.table("rev_dependence.tex"), "@{}lrrr@{}", ["DEFF", r"Cov.\ $0.05$", r"Cov.\ $0.15$", r"Proxy $0.15$"], body,
                  midrules_after=[4], notes="SAA recertified with Clopper-Pearson on n/DEFF and k/DEFF (macro %); correlations over known-SCM candidates of all roles")
