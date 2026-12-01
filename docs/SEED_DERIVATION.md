# Seed and random-stream derivation (exact, as implemented)

`saa_xai.rng.derived_seed(root, *parts)` = first 8 bytes (big-endian) of
`SHA-256("root|part1|part2|...")` modulo `2^32 − 1`, where every part is converted with `str()` and
**all** parts are joined with `"|"`; `numpy_rng(root, *parts)` = `numpy.random.default_rng(derived_seed(root, *parts))`.
`root` is the experiment seed `s ∈ {1, …, 30}`. v0.4.0 does not change any of these derivations
(the v0.4.0 pilot blocks reproduce v0.3.4 bit for bit).

| Stream | Derivation | Depends on |
|---|---|---|
| Factual data (SCM sample / real-data permutation) | `numpy_rng(s, dataset, "data")` | seed, dataset |
| Five-way split | `default_rng(derived_seed(s, dataset, "split"))` | seed, dataset |
| Predictor (LR / RF / HGB) | `random_state = s` | seed only |
| Recourse generation (per candidate) | `numpy_rng(s, role, generator, index, "generator")` | seed, role, generator, instance index — **not** dataset or predictor |
| Oracle, 128 executions | `numpy_rng(s, role, generator, index, "oracle")` | same as above |
| Evidence (only IR uses randomness, 32 executions) | `numpy_rng(s, role, generator, index, "evidence")` | same as above |
| Comparator scores (per split) | `numpy_rng(s, dataset, predictor, generator, comparator, role)`; ReachML seeds NumPy's legacy RNG from this stream inside a save/restore block; `execution_robustness_control` draws a child generator from it | seed, dataset, predictor, generator, comparator, role |
| Risk model / Platt | `random_state = derived_seed(s, dataset, predictor, "risk")` (lbfgs is deterministic) | — |
| Ablation / supervised models | `derived_seed(s, dataset, predictor, "ablation", variant)` / `(…, "supervised", name)` | — |
| LOGO models | `derived_seed(s, dataset, predictor, "cross_generator")` | — |
| Coverage-matched random control | `numpy_rng(s, dataset, predictor, generator, alpha, "matched_random")` | — |
| Shift: SCM factual sample | `numpy_rng(s, dataset, "shift", m)` (750 rows) | seed, dataset, magnitude |
| Shift: candidates / oracle / evidence | block seed `s' = derived_seed(s, m, "shift")`, then `numpy_rng(s', "shift_<m>", generator, index, stage)` | seed, magnitude, generator, index — **not** dataset or predictor |
| Shift: comparator scores | `numpy_rng(s, dataset, predictor, generator, comparator, "shift", m)` | — |
| Gate-cal scaling extra rows | `numpy_rng(s, dataset, "gate_cal_extra")` | seed, dataset |
| MC study | `numpy_rng(s, role, generator, index, "oracle", "mc512" / "mc1024")`, `(…, "evidence", "ir128")`, `(…, "oracle"/"evidence", "noise", factor)` | as generation |

Here `role ∈ {assurance_train, risk_cal, gate_cal, test}` and `index` is the row index of the factual
instance in the block's sample (the `instance_id` is `"<role>:<index>"`).

**Consequence (common random numbers).** Within one seed, the same `(role, generator, index)` stream is
reused for every dataset and every predictor. Across predictors of the same dataset and seed the
factual instance, the split and the random streams are identical (only the predictor differs); across
datasets only the stream is shared (different factual rows). Each certificate is computed within one
(dataset, predictor, seed, generator) family, whose gate-cal candidates come from distinct instances;
the shared streams create dependence *between* families, not within a certificate. The analysis
`dependence` quantifies it (`ResFailCorrCrossPredictor`, `ResFailCorrCrossDomainStream`).
