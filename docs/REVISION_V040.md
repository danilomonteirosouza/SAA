# v0.4.0 — changes for the IEEE Access revision (Access-2026-46307)

The confirmatory endpoint is **unchanged**: test coverage at α = 0.05, SAA-XAI vs
`reachml_responsiveness_official`, six known-SCM domains, one-sided exact Wilcoxon paired by domain.
All other FULL settings (10 domains, 3 predictors, seeds 1–30, generators and their budgets,
comparators, splits, oracle 128 / IR 32 runs) are identical to `configs/archive/full_v034.yaml`.
A v0.4.0 re-execution reproduces every v0.3.4 block bit-for-bit on the unchanged paths
(candidates, evidence, labels, SAA risk scores, certificates and all original comparator results);
this was verified on pilot blocks and is checked for the 630 pre-patch blocks by `patch_prepost`.

## Pipeline corrections (decided by the author)
| Item | v0.3.4 | v0.4.0 |
|---|---|---|
| LOGO threshold family (I1, R1.15) | up to 31 quantiles + release-all (m ≤ 32) from the **source** generators' risk-cal | 5 quantiles + release-all (m ≤ 6) from the **held-out generator's own** risk-cal scores (no labels); risk model + Platt fitted without the held-out generator (`cross_generator.py`) |
| Shift oracle / IR (I2) | max(20, 128//2) = 64 / max(10, 32//2) = 16 executions | 128 / 32, identical to in-distribution (`shift_oracle_samples`, `shift_robustness_samples`) |

## New per-candidate artifacts
* `candidate_scores.csv` — every split (assurance-train, risk-cal, gate-cal, test): `saa_raw`, `saa`
  (calibrated), the 9 comparator scores, derived scores and supervised-comparator risks.
* `reachml_responsiveness.csv` — raw official ReachML responsiveness matrix + action mask + |Δ|.
* `runtime_metrics.csv` — stage timings (`seconds_generation`, `seconds_oracle`, `seconds_evidence`,
  `seconds_baselines`, `seconds_risk_fit`, `seconds_revision_methods`, `seconds_shift`).

## New comparators (all certified with the identical generator-specific rule)
* `sup__<comparator>` (R1.5, R3.M3): logistic risk model (C = 1, standardised) on assurance-train with the
  comparator score as the only covariate → Platt on risk-cal → 5 risk-cal quantiles + release-all per
  generator → Clopper–Pearson/Bonferroni on gate-cal → test. Also `sup__all_comparators` (9 scores)
  and `sup__saa_plus_all` (6 signals + 9 scores).
* `reachml_agg_{mean,min,wmean,noisyor,product}` and their supervised versions (R1.6; see
  `REACHML_CANDIDATE_MAPPING.md`).
* `rule_if_ca_ir` (deterministic overlap rule) and `signals_mean_unsupervised` (R1.7, R3.M1).
* Joint ablations `only_CC_PL_NE` (= without {IF, CA, IR}), `only_IF_CA_IR`, `no_IF_CA`, `no_IF_IR`,
  `no_CA_IR`, `only_<signal>` (ablation_results.csv also stores AURC and the selected threshold).

## Statistics
`statistical_tests.csv` reproduces the original family exactly (9 original comparators × 4 metrics ×
4 α, Holm over the 120 secondary rows). New comparators never enter it. `statistical_tests_posthoc.csv`
holds families declared **after** peer review (`analysis_role = posthoc`): reduced family vs ReachML
(AURC once + coverage + useful coverage at α = 0.15; m = 3), wide family vs ReachML, supervised,
ReachML-aggregation and signal-rule families, each with its own Holm adjustment.

## Exploratory gate-cal scaling (R3.M2, R5, R7)
`split_instance_caps`, `gate_cal_extra_samples`, `gate_cal_size_grid` (see `configs/gatecal_scaling.yaml`).
Extra i.i.d. SCM rows are appended *after* the original gate-cal rows; certification is evaluated on
nested prefixes n ∈ {100, 250, 450} with the same risk model, calibrator and thresholds
(`gatecal_scaling_results.csv`); equivalence with separate runs is unit-tested.

## Engineering
* Fresh runs commit every alpha/block through the crash-safe append journal (previously the whole
  in-memory table was rewritten at every alpha); appends follow the existing CSV header.
* `saa-xai run --shard-domains/--shard-models/--shard-seeds` and `saa-xai merge` (identical results to an
  unsharded run; unit-tested). `scripts/run_revision.py` orchestrates shards, merge, studies, analyses.
* A completed run of another package version (e.g. the archived `results/full`) can never be deleted
  by a fresh run (`safety.archived_run_version`).
* Post-execution analyses: `python -m saa_xai.revision.run_all` (see `REPRODUCING_REVISION.md`).
