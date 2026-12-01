# ReachML feature responsiveness → candidate-level release score (R1.6)

**Official part (authors' code).** `reachml==0.2.0a1` (revision `d8cf19f9…`, wheel SHA-256 in
`configs/publication_dependency_lock.yaml`). For each factual point `x` of a candidate, the project calls
`reachml.ResponsivenessScorer(action_set, method="sample")(X, model, n=50)` and obtains one
responsiveness value `r_j(x) ∈ [0, 1]` per feature `j` (fraction of sampled feasible single-feature
actions on `j` that flip the predictor to the target class). The `ActionSet` is built from
predictor-train only: `actionable = mutable`, `lb/ub` = the experiment's absolute bounds,
`step_direction ∈ {0, +1, −1}` from the constraint direction and signed step bounds
`step_lb = lower − max_i X_ij`, `step_ub = upper − min_i X_ij` (so the global interval is reachable
from every predictor-train value). If ReachML infers a discrete grid for a feature whose experiment
constraint has `step = None`, the element is replaced by a `FloatActionElement` (the "patch").

**Our mapping (adaptation, not part of ReachML).** Let `C(r) = {j : candidate r intervenes directly on j}`
(the action mask; descendants changed only through the SCM are not included). The candidate score
(lower = safer, as for every gate in the protocol) is

    s_agg(r) = 1 − agg({ r_j(x) : j ∈ C(r) })        and  s_agg(r) = 1 if C(r) = ∅,

with `r_j` clipped to `[0, 1]`. Aggregations (`saa_xai.baselines.reachml_aggregate`):

| name | `agg` | role |
|---|---|---|
| `max` | `max_j r_j` | **v0.3.4 mapping**, method `reachml_responsiveness_official` (primary comparator) |
| `mean` | `(1/|C|) Σ_j r_j` | sensitivity, method `reachml_agg_mean` |
| `min` | `min_j r_j` | sensitivity, `reachml_agg_min` |
| `wmean` | `Σ_j |Δ_j| r_j / Σ_j |Δ_j|` (Δ = direct action change; plain mean if all Δ = 0) | `reachml_agg_wmean` |
| `noisyor` | `1 − Π_j (1 − r_j)` | `reachml_agg_noisyor` |
| `product` | `Π_j r_j` | `reachml_agg_product` |

All variants are computed from the **same persisted raw matrix** (`csv/reachml_responsiveness.csv`:
JSON lists `responsiveness`, `action_mask`, `abs_action_delta`, plus `n_changed`), so no additional
ReachML sampling is involved. Each variant is evaluated (i) unsupervised, with the identical
generator-specific risk-cal threshold family and gate-cal certificate, and (ii) supervised
(`sup__reachml_agg_<agg>`), i.e. the SAA pipeline with the variant score as the only covariate.
The analysis `reachml_aggregation` additionally stratifies AURC by `|C(r)| ∈ {1, 2, ≥3}`.
