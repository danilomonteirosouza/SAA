"""Worked example (R3 minor 1), protocol/reproducibility tables (R1.13, R3.M4), patch checks (R1.12)."""
from __future__ import annotations

import importlib
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..calibration import logit, make_calibrator
from ..config import load_config
from ..domains import get_domain, primary_inference_domains
from ..risk import ActionabilityRiskModel
from ..risk_control import certify_thresholds, fixed_threshold_grid
from ..rng import derived_seed, numpy_rng
from ..splits import stratified_five_way_split
from .common import Ctx
from .compare_runs import PRE_PATCH_DOMAINS, compare_baseline, compare_candidates, compare_statistics, summarize
from .data import EVIDENCE, RunData
from .refit import pooled
from .tables import alpha_label, dec, integer, pct, write_tabular


# ------------------------------------------------------------------ A20 worked example
def worked_example(ctx: Ctx, *, dataset="credit_scm", model="logistic", seed=1, generator="care_reference", alpha=0.15) -> None:
    keys = ctx.keys("A20_worked_example")
    sc = ctx.scores()
    block = sc[(sc.dataset == dataset) & (sc.model == model) & (sc.seed == seed)]
    if block.empty:
        return
    train = pooled(block, "assurance_train"); rc = pooled(block, "risk_cal")
    rs = derived_seed(int(seed), dataset, model, "risk")
    rm = ActionabilityRiskModel(seed=rs).fit(train[EVIDENCE].to_numpy(float), train.actionable.to_numpy(bool))
    cal = make_calibrator("platt", seed=rs).fit(rm.predict_failure_probability(rc[EVIDENCE].to_numpy(float)), (~rc.actionable.to_numpy(bool)).astype(int))
    scaler = rm._pipeline.named_steps["scale"]; lr = rm._pipeline.named_steps["logistic"]
    g = block[block.generator == generator]
    rcg = g[g.split == "risk_cal"]; gcg = g[g.split == "gate_cal"]; te = g[g.split == "test"]
    score = lambda f: cal.transform(rm.predict_failure_probability(f[EVIDENCE].to_numpy(float)))
    thresholds = fixed_threshold_grid(score(rcg), points=min(ctx.threshold_points, max(2, len(rcg))))
    cert = certify_thresholds(score(gcg), (~gcg.actionable.to_numpy(bool)).astype(int), thresholds, alpha=alpha, delta=ctx.delta, min_accept=ctx.min_gate_accept)
    te_scores = score(te)
    released = te_scores <= cert.threshold if cert.threshold is not None else np.zeros(len(te), bool)
    pick = int(np.argmin(np.where(released, te_scores, np.inf))) if released.any() else int(np.argmin(te_scores))
    row = te.iloc[pick]
    x = row[EVIDENCE].to_numpy(float)
    z = (x - scaler.mean_) / scaler.scale_
    eta = float(lr.intercept_[0] + z @ lr.coef_[0])
    raw = 1 / (1 + math.exp(-eta))
    if cal._model is not None:
        a_p, b_p = float(cal._model.coef_[0, 0]), float(cal._model.intercept_[0])
    else:
        a_p, b_p = float("nan"), float("nan")
    cal_risk = float(cal.transform(np.asarray([raw]))[0])
    decision = "Action" if (cert.threshold is not None and cal_risk <= cert.threshold) else "Abstain"
    steps = []
    short = ["IF", "CC", "PL", "NE", "CA", "IR"]
    for k, sig in enumerate(EVIDENCE):
        steps.append({"step": "1 signal", "quantity": short[k], "value": x[k], "detail": f"z={z[k]:.4f}; coef={lr.coef_[0][k]:.4f}; mean={scaler.mean_[k]:.4f}; sd={scaler.scale_[k]:.4f}"})
    steps += [{"step": "2 logit", "quantity": "eta = b0 + sum coef*z", "value": eta, "detail": f"b0={lr.intercept_[0]:.4f}"},
              {"step": "3 raw risk", "quantity": "sigmoid(eta)", "value": raw, "detail": ""},
              {"step": "4 Platt", "quantity": "sigmoid(a*logit(p)+b)", "value": cal_risk, "detail": f"a={a_p:.4f}; b={b_p:.4f}"},
              {"step": "5 threshold", "quantity": f"certified threshold (alpha={alpha:g})", "value": cert.threshold if cert.threshold is not None else float("nan"), "detail": f"U={cert.upper_risk_bound:.4f}; gate-cal accepted={cert.accepted}/{cert.candidates_tested}; m={len(cert.certificates)}"},
              {"step": "6 decision", "quantity": "release if q <= threshold", "value": float(decision == "Action"), "detail": decision},
              {"step": "7 oracle", "quantity": "s_hat_128 / label", "value": float(row.success_probability), "detail": "actionable" if bool(row.actionable) else "non-actionable"}]
    pd.DataFrame(steps).assign(dataset=dataset, model=model, seed=seed, generator=generator, instance_id=row.instance_id).to_csv(ctx.csv("worked_example.csv"), index=False)
    for k, s in enumerate(short):
        keys.add(f"ResExSignal{s.capitalize()}", x[k], "dec4")
    keys.add("ResExLogit", eta, "dec4"); keys.add("ResExRawRisk", raw, "dec4"); keys.add("ResExCalRisk", cal_risk, "dec4")
    keys.add("ResExThreshold", cert.threshold if cert.threshold is not None else float("nan"), "dec4")
    keys.add("ResExDecision", decision, "text")
    keys.add("ResExOracleSuccess", float(row.success_probability), "dec4")
    keys.add("ResExOracleLabel", "actionable" if bool(row.actionable) else "non-actionable", "text")
    ctx.save_keys(keys)
    body = []
    for k, s in enumerate(short):
        body.append([f"Signal {s}", dec(x[k]), f"std.\\ ${z[k]:.3f}$, $w={lr.coef_[0][k]:.3f}$"])
    body += [["Linear predictor $\\eta$", dec(eta), f"$w_0={lr.intercept_[0]:.3f}$"], ["Raw risk $\\sigma(\\eta)$", dec(raw), ""],
             ["Platt-calibrated risk $\\widehat q$", dec(cal_risk), f"slope ${a_p:.3f}$, intercept ${b_p:.3f}$"],
             [f"Certified threshold ($\\alpha={alpha_label(alpha)}$)", dec(cert.threshold) if cert.threshold is not None else "none", f"$U={cert.upper_risk_bound:.4f}$, $n={cert.accepted}$"],
             ["Decision", decision, ""], ["Protocol label: $\\widehat s_{128}$ / outcome", dec(row.success_probability), "actionable" if bool(row.actionable) else "non-actionable"]]
    write_tabular(ctx.table("rev_worked_example.tex"), r"@{}l@{\hspace{3pt}}r@{\hspace{8pt}}l@{}", ["Step", "Value", "Detail"], body,
                  notes=f"{dataset}, {model}, seed {seed}, {generator}, test candidate {row.instance_id}")


# ------------------------------------------------------------------ A16 protocol tables + signal definitions
SIGNAL_DEFINITIONS = [
    ("IF", "Individual feasibility", r"$1$ if $L(r)$; otherwise $\max\{0,\,1-|\mathcal V(r)|/\max(1,|C(r)|)\}$, $\mathcal V$ = violated constraint checks (bounds, immutability, direction, step), $C$ = directly changed features"),
    ("CC", "Causal consistency", r"$\exp(-5\,\mathrm{RMSE}_j[(x'_j-\tilde x_j)/(u_j-l_j)])$, $\tilde x$ = SCM counterfactual of $x$ under the candidate's direct intervention"),
    ("PL", "Data plausibility", r"$\exp(-\bar d_k(x')/d_0)$, $\bar d_k$ = mean distance to the $k=15$ nearest predictor-train points after median/IQR standardisation, $d_0$ = median positive within-train $k$NN distance"),
    ("NE", "Nominal effectiveness", r"$p_f(y=1\mid x')$, predictor probability of the target class at the proposed state"),
    ("CA", "Cost affordability", r"$\exp(-c(r)/b)$, $c(r)=\sum_j w_j|\Delta_j|/(u_j-l_j)$ over direct actions, $b$ = budget ($\mathbb 1[c=0]$ if $b=0$)"),
    ("IR", "Implementation robustness", r"$\frac1{32}\sum_{t=1}^{32}\mathbb 1[\text{valid}(x^{(t)})\wedge f(x^{(t)})=1]$, $x^{(t)}$ = SCM propagation of the direct action plus $\mathcal N(0,(\sigma_e(u_j-l_j))^2)$ noise; invalid states count as failures"),
]


def _scm_equation(domain) -> list[str]:
    lines = []
    names = domain.feature_names
    W = domain.scm.weights; b = domain.scm.intercept; s = domain.scm.noise_std
    def var(n: str) -> str:  # multi-letter variable names upright (IEEE math style)
        return "\\mathrm{" + n.replace('_', chr(92) + '_') + "}"
    for j, name in enumerate(names):
        terms = [f"{W[j, k]:+.2f}\\,{var(names[k])}" for k in range(j) if W[j, k] != 0]
        rhs = ((f"{b[j]:.2f}" if b[j] else "") + (" " + " ".join(terms) if terms else "")).strip()
        if rhs.startswith("+"):  # no intercept: the first coefficient carries no plus sign
            rhs = rhs[1:]
        eps = f"\\varepsilon_{{{j + 1}}}"
        lines.append(f"${var(name)} := {(rhs + ' + ') if rhs else ''}{eps}$, ${eps}\\sim\\mathcal N(0,{s[j]:.2f}^2)$")
    return lines


# Nonlinear outcome terms g_d of SyntheticDomain.label (domains.py), by mechanism, with the feature indices used there:
# (numpy function, LaTeX template whose {i} is the name of feature i). protocol_tables checks every term numerically.
_LABEL_TERMS = {
    "linear": (lambda X: np.zeros(len(X)), "0"),
    "interaction": (lambda X: 0.85 * np.tanh(X[:, 2] * X[:, 3]) + 0.45 * X[:, 4] * X[:, 5] - 0.30 * X[:, 1] ** 2,
                    r"{{0.85\tanh({2}\cdot{3})}}+{{0.45\,{4}\cdot{5}}}-{{0.30\,{1}^2}}"),
    "threshold": (lambda X: 0.90 * (X[:, 3] > 0.35) - 0.85 * (X[:, 4] > 0.45) + 0.55 * np.tanh(X[:, 2] * X[:, 3]),
                  r"{{0.90\,\mathbb I[{3}>0.35]}}-{{0.85\,\mathbb I[{4}>0.45]}}+{{0.55\tanh({2}\cdot{3})}}"),
    "quadratic": (lambda X: 0.70 * X[:, 1] * X[:, 4] - 0.60 * X[:, 3] ** 2 + 0.45 * np.tanh(X[:, 2]),
                  r"{{0.70\,{1}\cdot{4}}}-{{0.60\,{3}^2}}+{{0.45\tanh({2})}}"),
    "oscillatory": (lambda X: 0.75 * np.sin(1.2 * X[:, 4]) + 0.65 * X[:, 1] * X[:, 2] - 0.35 * X[:, 2] ** 2,
                    r"{{0.75\sin(1.2\,{4})}}+{{0.65\,{1}\cdot{2}}}-{{0.35\,{2}^2}}"),
    "piecewise": (lambda X: 0.95 * ((X[:, 2] > 0) & (X[:, 4] > 0)) - 0.80 * ((X[:, 1] < 0) & (X[:, 5] < 0)) + 0.45 * np.sin(X[:, 3] * X[:, 4]),
                  r"{{0.95\,\mathbb I[{2}>0\wedge{4}>0]}}-{{0.80\,\mathbb I[{1}<0\wedge{5}<0]}}+{{0.45\sin({3}\cdot{4})}}"),
}


def _domain_label(name: str) -> str:
    return name.replace("_scm", "").replace("_", " ").capitalize()


def _label_mechanism(d, X: np.ndarray) -> str:
    """beta, beta_0 and g_d of the outcome y = 1[beta^T x + beta_0 + g_d(x) >= 0], verified against d.label on X."""
    g_fun, g_tex = _LABEL_TERMS[d.target_kind]
    score = X @ np.asarray(d.target_weights, dtype=float) + d.target_bias + g_fun(X)
    disagree = (score >= 0.0).astype(int) != d.label(X)
    if np.any(disagree & (np.abs(score) > 1e-9)):
        raise AssertionError(f"label mechanism of {d.name} does not reproduce domains.py")
    names = ["\\mathrm{" + n.replace("_", chr(92) + "_") + "}" for n in d.feature_names]
    beta = ", ".join(f"{v:.2f}" for v in d.target_weights)
    return f"{d.target_kind}; $\\beta=({beta})$, $\\beta_0={d.target_bias:.2f}$; \\newline $g_d={g_tex.format(*names)}$"


def protocol_tables(ctx: Ctx, config_path: Path | None = None) -> None:
    keys = ctx.keys("A16_protocol")
    cfg = load_config(config_path) if config_path else None
    exp = cfg.experiment if cfg else {}
    write_tabular(ctx.table("rev_signal_definitions.tex"), "llp{9cm}", ["Signal", "Name", "Exact definition (as implemented in \\texttt{evidence.py})"],
                  [[a, b, c] for a, b, c in SIGNAL_DEFINITIONS], notes="all signals in [0,1], higher = more favourable; risk model uses standardised signals")
    eq_rows, cons_rows = [], []
    ratios = []
    for name in primary_inference_domains():
        d = get_domain(name)
        eqs = _scm_equation(d)
        X, _ = d.sample(20000, np.random.default_rng(12345))
        eq_rows.append([_domain_label(name), " \\newline ".join(eqs), _label_mechanism(d, X)])
        ctxd = d.context
        for c in ctxd.constraints:
            cons_rows.append([_domain_label(name), c.name.replace("_", "\\_"), "yes" if c.mutable else "no", c.direction, "--" if c.step is None else f"{c.step:.2f}", f"{c.cost_weight:.2f}", f"[{c.lower:g}, {c.upper:g}]", f"{ctxd.budget:.2f}", f"{ctxd.execution_noise_scale:.2f}"])
        sd = X.std(axis=0)
        for j, c in enumerate(ctxd.constraints):
            if c.mutable:
                ratios.append(ctxd.execution_noise_scale * (c.upper - c.lower) / sd[j])
    write_tabular(ctx.table("rev_scm_equations.tex"), r"@{}p{2.0cm}@{\hspace{4pt}}p{10.0cm}@{\hspace{4pt}}p{5.3cm}@{}", ["Domain", "Structural equations (topological order)", "Label mechanism"], eq_rows,
                  notes="known SCMs; support [-4.5, 4.5] per feature; factual draws by rejection sampling inside the support; target y=1[score>=0] (domains.py)")
    write_tabular(ctx.table("rev_constraints.tex"), "@{}llllrrlrr@{}", ["Domain", "Feature", "Mutable", "Direction", "Step", "Cost $w_j$", "Bounds", "Budget $b$", "Noise $\\kappa$"], cons_rows,
                  notes="execution noise s.d. = kappa x (upper - lower)")
    keys.add("ResExecNoiseSdMin", float(min(ratios)), "num2", note="execution-noise s.d. / empirical feature s.d. (mutable SCM features)")
    keys.add("ResExecNoiseSdMax", float(max(ratios)), "num2")
    proxy = [["Feature subset", "first 8 columns in dataset order (Iris: 4); first column immutable, others mutable, direction any, no step, cost weight 1"],
             ["Structural proxy", "linear-Gaussian SCM fitted on predictor-train by least squares in column order (column $j$ regressed on columns $<j$); residual s.d. floor $10^{-3}$"],
             ["Bounds", "predictor-train min/max padded by $\\max(0.25, 0.05\\times\\mathrm{range})$"],
             ["Budget / noise", "budget 1.15; execution-noise scale 0.08"],
             ["Binary tasks", "Breast Cancer: original target; Wine and Iris: classes 0 vs.\\ 1; Diabetes: $y=\\mathbb I[\\text{target}\\ge140]$"],
             ["Sampling", "all rows used once (no bootstrap), stratified 5-way split; shift: $+\\mu\\times\\mathrm{IQR}$ on mutable features of held-out test rows, clipped"]]
    write_tabular(ctx.table("rev_proxy_protocol.tex"), r"l>{\raggedright\arraybackslash}p{11cm}", ["Item", "Real-data stress benchmark procedure (structural proxy, not causal ground truth)"], proxy)
    gs = exp.get("generator_settings", {})
    bs = exp.get("baseline_settings", {})
    hyp = [["Predictors", "logistic regression: lbfgs, max\\_iter 3,000; random forest: 160 trees, n\\_jobs 1; histogram gradient boosting: sklearn defaults; all with random\\_state = seed"],
           ["Risk model", "standardized 6 signals; logistic regression, $C=1$ ($\\ell_2$), max\\_iter 3,000; label = protocol failure $1-Y_A$"],
           ["Calibration", "Platt scaling on the logit of the raw risk, fitted on the risk-calibration role (all generators pooled)"],
           ["Threshold family", f"{exp.get('threshold_grid_points', 5)} risk-calibration quantiles of the generator's own scores + release-all ($m\\le{int(exp.get('threshold_grid_points', 5)) + 1}$, duplicates removed)"],
           ["Certificate", f"one-sided Clopper--Pearson, Bonferroni $\\delta/m$, $\\delta={exp.get('confidence_delta', 0.05)}$, min accepted {exp.get('min_gate_accept', 20)}; largest-coverage certified threshold"],
           ["Protocol label", f"{exp.get('oracle_samples', 128)} executions; $\\widehat s\\ge{float(exp.get('oracle_success_threshold', 0.8)):.2f}$, $\\widehat v\\ge0.95$, admissible ($L$), within budget ($B$)"],
           ["Evidence", f"IR with {exp.get('robustness_samples', 32)} executions; plausibility $k={exp.get('plausibility_neighbors', 15)}$"],
           ["Shift (v0.4.0)", f"label {exp.get('shift_oracle_samples', exp.get('oracle_samples', 128))} / IR {exp.get('shift_robustness_samples', exp.get('robustness_samples', 32))} executions (original run: 64 / 16)"],
           ["Generators", f"FACE $k={gs.get('face_neighbors')}$; CARE-style {gs.get('care_population')} proposals, {gs.get('care_generations')} rounds; causal oracle {gs.get('causal_oracle_candidates')} cand.; MOEA population {gs.get('moea_population')}, {gs.get('moea_generations')} generations; iCARMA {gs.get('icarma_candidates')} cand., actionable frac.\\ {gs.get('icarma_actionable_fraction')}, pref.\\ $\\sigma$ {gs.get('icarma_preference_sigma')}"],
           ["Comparators", f"reachable-set max states {int(bs.get('verification_max_states', 0)):,}, {bs.get('verification_points_per_feature')} pts/feature; feature responsiveness {bs.get('frs_samples')} samples; ReachML {bs.get('reachml_responsiveness_samples')} samples; execution robustness {bs.get('execution_robustness_samples')}"],
           ["Candidate cap", f"first {exp.get('max_recourse_instances_per_split')} predicted-unfavorable instances per role (shuffled stratified split order); one candidate per instance and generator"],
           ["Seeds", "data: H(seed, domain, `data'); split: H(seed, domain, `split'); candidates/oracle/evidence: H(seed, role, generator, index, stage); H~=~SHA-256-derived 32-bit"],
           ["Data", f"{int(exp.get('samples_per_domain', 0)):,} factual rows per SCM block; split 40/20/15/15/10\\%"]]
    # Single column (\columnwidth = 241.8 pt in ieeeaccess): 1.4 + 6.9 cm + 4 pt = 239.3 pt.
    write_tabular(ctx.table("rev_hyperparameters.tex"), r"@{}p{1.4cm}@{\hspace{4pt}}p{6.9cm}@{}", ["Component", "Setting (code and configs/full.yaml)"], hyp,
                  notes=r"single-column table: fits \columnwidth in \scriptsize")
    # Crosswalk (R1.13): every table/figure of the article and supplement -> generating code -> input.
    # Crosswalk (R1.13): numbers follow the float order of the article and of the supplement.
    rows = [
        (r"Tables~1 and 4, Figs.~1 and 2; Table~S1", "static / conceptual (literature review, TikZ); no code", "none"),
        ("Fig.~3 (protocol diagram, TikZ)", "static / conceptual; mirrors pipeline.py", "none"),
        (r"Table~2 (94/62/46/30 and $U$; typed in the article)", r"closed form: protocol.py minimum\_zero\_failure\_upper\_bound; analyses\_design.py zero\_failure\_n", r"none (no data)"),
        (r"Table~3 = rev\_worked\_example", r"analyses\_misc.py: worked\_example", r"evidence + labels (credit, logistic, seed 1)"),
        ("Table~5", "static: settings of configs/full.yaml", "configs/full.yaml"),
        (r"Table~6 = rev\_generator\_feasibility; Table~S2 = rev\_zero\_failure\_grid (closed form)", r"analyses\_design.py: design", r"actionability\_labels.csv (Table~S2: none)"),
        (r"Table~7, Tables~S11--S12 = rev\_main\_primary, rev\_main\_proxy; Fig.~5 = rev\_budget\_coverage", r"analyses\_main.py: main\_results", r"baseline\_results.csv, actionability\_labels.csv"),
        (r"Fig.~4 = rev\_risk\_coverage\_primary; Fig.~S1 = rev\_risk\_coverage\_proxy; Table~S16 = rev\_matched", r"analyses\_main.py: matched\_coverage", r"candidate\_scores.csv, labels, baseline\_results.csv"),
        (r"Table~8, Table~S14 = rev\_supervised", r"analyses\_v040.py: supervised", r"baseline\_results.csv"),
        (r"Table~9, Table~S15 = rev\_stats", r"inference.py; analyses\_main.py: statistics\_keys", r"baseline\_results.csv, statistical\_tests*.csv"),
        (r"Table~10 = rev\_stage\_decomposition", r"analyses\_design.py: stage\_decomposition", r"evidence + labels + scores"),
        (r"Table~11 = rev\_overlap; Table~S17 = rev\_joint\_ablation", r"analyses\_design.py: overlap", r"evidence + labels; ablation\_results.csv"),
        (r"Fig.~6, Table~S26 = rev\_gatecal\_scaling", r"analyses\_v040.py: gatecal\_scaling", r"gatecal\_scaling\_results.csv (gate-calibration run)"),
        (r"Tables~12--15, Tables~S4, S5, S7, S10 = rev\_scm\_equations, rev\_constraints, rev\_hyperparameters, rev\_crosswalk; Table~S6 = rev\_proxy\_protocol",
         r"analyses\_misc.py: protocol\_tables", r"domains.py, configs/full.yaml (code, no results)"),
        (r"Table~S19 = rev\_shift; Table~S20 = rev\_calibration", r"analyses\_main.py: calibration\_shift\_keys", r"risk\_predictions.csv, evidence + labels + scores, shift\_results.csv, baseline\_results.csv"),
        (r"Table~S13 = rev\_ci; Figs.~S2--S3 = rev\_heterogeneity\_generator, rev\_distribution\_aurc", r"analyses\_main.py: heterogeneity", r"baseline\_results.csv, labels"),
        (r"Table~S29 = rev\_heterogeneity\_aurc", r"analyses\_main.py: heterogeneity\_aurc", r"baseline\_results.csv"),
        (r"Table~S18 = rev\_logo", r"cross\_generator.py; analyses\_main.py: logo", r"cross\_generator\_results.csv, baseline\_results.csv"),
        (r"Table~S21 = rev\_runtime", r"analyses\_main.py: runtime", r"runtime\_metrics.csv, actionability\_labels.csv"),
        (r"Table~S22 = rev\_label\_stability", r"analyses\_design.py: label\_stability", r"labels + SAA scores"),
        (r"Tables~S24, S25, S30 = rev\_sens\_oracle, rev\_sens\_cert, rev\_sens\_family\_size", r"analyses\_design.py: sensitivity, family\_size\_sensitivity", r"evidence + labels + scores"),
        (r"Tables~S3, S28 = rev\_iid, rev\_dependence", r"analyses\_design.py: iid, dependence", r"candidates, labels, scores, baseline\_results.csv"),
        (r"Tables~S8, S9 = rev\_reachml\_aggregation, rev\_reachml\_by\_nfeatures", r"analyses\_v040.py: reachml\_aggregation", r"reachml\_responsiveness.csv, candidate\_scores.csv, baseline\_results.csv"),
        (r"Table~S23 = rev\_mc\_stability (Monte Carlo run)", r"mc\_study.py; analyses\_v040.py: mc\_stability", r"mc\_agreement.csv, mc\_certification.csv"),
        (r"Table~S27 = rev\_patch\_prepost", r"analyses\_misc.py: patch\_prepost, patch\_branch\_check", r"results/full (archived) vs.\ results/full\_v040"),
        (r"every number in the text = generated/values.tex", r"scripts/build\_paper\_artifacts.py", r"analysis folder: keys/, tables/, figures/"),
    ]
    cross = [[a_, b_, c_] for a_, b_, c_ in rows]
    # Double-column table* (\textwidth ~ 18.2 cm): 6.4 + 6.0 + 4.8 cm + 4 tabcolsep.
    write_tabular(ctx.table("rev_crosswalk.tex"), r"@{}p{6.2cm}@{\hspace{4pt}}p{6.0cm}@{\hspace{4pt}}p{4.9cm}@{}",
                  [r"Article/supplement item and file", r"Generating code (src/saa\_xai/[revision/] or scripts/)", r"Input artifact (run csv/)"], cross,
                  notes="double-column table*; one command for everything: scripts/run_revision.py --profile full --seeds 30")
    ctx.save_keys(keys)


# ------------------------------------------------------------------ A15 patch checks
def patch_branch_check(ctx: Ctx, config_path: Path) -> None:
    """Rebuild the ReachML ActionSet of every pre-patch block and count features where the patched branch would fire."""
    keys = ctx.keys("A15_patch_check")
    cfg = load_config(config_path)
    exp = cfg.experiment
    try:
        reachml = importlib.import_module("reachml")
    except ImportError:
        ctx.notes.append("reachml not installed: patch branch check skipped")
        return
    rows = []
    for dataset in [d for d in PRE_PATCH_DOMAINS if d in exp["domains"]]:
        domain0 = get_domain(dataset)
        for model in exp["models"]:
            for seed in exp["seeds"]:
                seed = int(seed)
                X, y = domain0.sample(int(exp["samples_per_domain"]), numpy_rng(seed, dataset, "data"))
                split = stratified_five_way_split(y, dict(exp["split_proportions"]), seed=derived_seed(seed, dataset, "split"))
                domain = domain0.for_reference_data(X[split.predictor_train]) if hasattr(domain0, "for_reference_data") else domain0
                Xp = X[split.predictor_train]
                names = [str(c.name) for c in domain.context.constraints]
                action_set = reachml.ActionSet(pd.DataFrame(Xp, columns=names))
                fired = [names[j] for j, c in enumerate(domain.context.constraints) if c.step is None and bool(getattr(action_set[names[j]], "discrete", False))]
                rows.append({"dataset": dataset, "model": model, "seed": seed, "features_where_patch_fires": "|".join(fired), "fires": bool(fired)})
    pc = pd.DataFrame(rows)
    pc.to_csv(ctx.csv("patch_check.csv"), index=False)
    keys.add("ResPatchBlocksChecked", len(pc), "int")
    keys.add("ResPatchBranchFired", int(pc.fires.sum()) if len(pc) else 0, "int")
    ctx.save_keys(keys)


def patch_prepost(ctx: Ctx, old_root: Path) -> None:
    """Archived v0.3.4 vs re-execution under the final code (R1.12).

    Arm ``pre-patch``: the 630 blocks executed before the ReachML adapter patch (6 SCM + Breast
    Cancer).  Arm ``control``: the 270 blocks executed after the patch (Wine, Iris, Diabetes), which
    must also be identical on every unchanged path; a difference there would point to a cause other
    than the patch.
    """
    from .data import method_label
    keys = ctx.keys("P03_patch_prepost")
    old = RunData(old_root)
    new = ctx.run
    original = {"SAA", "no_gate", "random_matched_coverage_diagnostic", "cost", "distance", "predictive_uncertainty", "candidate_verification_control",
                "reachable_set_verification_adapted_iclr2024", "feature_responsiveness_adapted_iclr2025", "reachml_responsiveness_official", "execution_robustness_control", "random"}
    all_old = set(old.read("baseline_results.csv", usecols=["dataset"])["dataset"].unique())
    control_domains = sorted(all_old - set(PRE_PATCH_DOMAINS))
    arms = {"pre-patch": list(PRE_PATCH_DOMAINS), "control": control_domains}
    summaries, cand_rows = [], []
    for arm, domains in arms.items():
        if not domains:
            continue
        diff = compare_baseline(old, new, domains=domains, methods=None)
        diff = diff[diff.method.isin(original)].assign(arm=arm)
        diff.to_csv(ctx.csv(f"patch_prepost_families_{arm.replace('-', '')}.csv"), index=False)
        summ = summarize(diff).assign(arm=arm)
        summaries.append(summ)
        cand = compare_candidates(old, new, domains=domains)
        for k, v in cand.items():
            cand_rows.append({"arm": arm, "file": k, **{kk: vv for kk, vv in v.items() if kk != "max_abs_diff"}, **{f"maxdiff_{c}": d for c, d in v["max_abs_diff"].items()}})

        def mx(method, col, diff=diff):
            sub = diff[diff.method == method][f"absdiff_{col}"]
            return float(sub.replace(np.inf, np.nan).max()) if len(sub) else float("nan")

        if arm == "pre-patch":
            keys.add("ResPatchMaxAbsDiffCovReach", mx("reachml_responsiveness_official", "coverage"), "pct3")
            keys.add("ResPatchMaxAbsDiffAurcReach", mx("reachml_responsiveness_official", "aurc"), "dec4")
            keys.add("ResPatchMaxAbsDiffCovSaa", mx("SAA", "coverage"), "pct3")
            keys.add("ResPatchFamiliesCompared", int(diff[diff.method == "SAA"].shape[0]), "int")
        else:
            allc = diff[[c for c in diff.columns if c.startswith("absdiff_coverage")]].replace(np.inf, np.nan)
            alla = diff[[c for c in diff.columns if c.startswith("absdiff_aurc")]].replace(np.inf, np.nan)
            keys.add("ResPatchControlMaxAbsDiffCov", float(allc.max().max()) if len(diff) else float("nan"), "pct3", note="270 post-patch blocks, all original methods and alphas")
            keys.add("ResPatchControlMaxAbsDiffAurc", float(alla.max().max()) if len(diff) else float("nan"), "dec4")
            keys.add("ResPatchControlFamiliesCompared", int(diff[diff.method == "SAA"].shape[0]), "int")
    summ = pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()
    summ.to_csv(ctx.csv("patch_prepost_summary.csv"), index=False)
    pd.DataFrame(cand_rows).to_csv(ctx.csv("patch_prepost_candidates.csv"), index=False)
    stats = compare_statistics(old, new)
    stats.to_csv(ctx.csv("patch_prepost_statistics.csv"), index=False)
    st_diff = stats[[c for c in stats.columns if c.startswith("absdiff_")]].replace(np.inf, np.nan)
    keys.add("ResPatchStatsMaxAbsDiffP", float(stats["absdiff_p_value"].replace(np.inf, np.nan).max()) if len(stats) else float("nan"), "pval",
             note="max |p(v0.3.4) - p(v0.4.0)| over the original statistical family")
    ctx.save_keys(keys)
    body = []
    if not summ.empty:
        for r in summ.sort_values(["arm", "method"], ascending=[False, True]).itertuples():
            if r.method == "random_matched_coverage_diagnostic":
                continue
            body.append([r.arm, method_label(r.method) if r.method != "no_gate" else "No gate", integer(r.families), pct(r.max_absdiff_coverage),
                         dec(r.max_absdiff_aurc), integer(r.n_diff_coverage), integer(r.n_diff_threshold)])
    write_tabular(ctx.table("rev_patch_prepost.tex"), "@{}llrrrrr@{}", ["Arm", "Method", "Family--budget pairs", r"max$|\Delta|$ cov.", r"max$|\Delta|$ AURC", r"$n_{\neq}$ cov.", r"$n_{\neq}$ thr."], body,
                  notes="pre-patch = 630 blocks (6 SCM + Breast Cancer); control = 270 post-patch blocks (Wine, Iris, Diabetes); archived v0.3.4 vs v0.4.0, all alphas")
