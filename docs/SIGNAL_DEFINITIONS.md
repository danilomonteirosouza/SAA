# Exact definitions of the six evidence signals (as implemented in `src/saa_xai/evidence.py`)

Notation: factual `x`, proposed state `x'`, direct intervention set `C(r)` (action mask), direct action
change `Δ_j = a_j − x_j`, feature bounds `[l_j, u_j]`, cost weights `w_j`, budget `b`, execution-noise
scale `σ_e`, predictor `f` with probability `p_f`. All signals lie in `[0, 1]`; higher is more favourable.

| Signal | Definition |
|---|---|
| **IF** individual feasibility | `1` if the candidate is legal (`L(r)`); otherwise `max(0, 1 − |V(r)| / max(1, |C(r)|))`, where `V(r)` is the list of **violated constraint checks** (out of bounds, immutable feature changed, wrong direction, off-step), counted per check (a feature can contribute more than one) and `|C(r)|` the number of directly changed features. |
| **CC** causal consistency | `exp(−5 · RMSE)`, `RMSE = sqrt(mean_j ((x'_j − x̃_j)/(u_j − l_j))²)`, `x̃` = SCM counterfactual of `x` under the candidate's direct intervention (abduction–action–prediction). |
| **PL** data plausibility | `exp(−d̄_k(x') / d_0)`; features standardised by predictor-train median and IQR (fallback s.d., then 1); `d̄_k` = mean Euclidean distance to the `k = 15` nearest predictor-train points; `d_0` = median of the positive distances among each predictor-train point's `k+1` nearest neighbours (self excluded by positivity). |
| **NE** nominal effectiveness | `p_f(y = 1 | x')`. |
| **CA** cost affordability | `exp(−c(r)/b)` with `c(r) = Σ_j w_j |Δ_j| / (u_j − l_j)` over direct actions; if `b = 0`, `1[c(r) = 0]`. |
| **IR** implementation robustness | `(1/32) Σ_t 1[valid(x^{(t)}) ∧ f(x^{(t)}) = 1]`, `x^{(t)}` = SCM propagation of the direct action with i.i.d. noise `N(0, (σ_e (u_j − l_j))²)` added to each directly changed feature; post-intervention states outside the support count as failures (denominator 32, not the number of valid states). |

Protocol label (oracle, `src/saa_xai/oracle.py`): `Y_A^{(128)} = L(r) ∧ B(r) ∧ (v̂₁₂₈ ≥ 0.95) ∧ (ŝ₁₂₈ ≥ 0.80)`,
with `B(r) ⇔ c(r) ≤ b`, `v̂` the fraction of 128 noisy executions inside the support and `ŝ` the fraction
of the 128 executions (invalid ones counting as failures) classified as the target class.

**Overlap by construction (R1.7, R3.M4):** IF = 1 ⇔ L(r) and CA ≥ e⁻¹ ⇔ B(r) exactly (same
functions); IR is an independent 32-run Monte Carlo estimate of the same quantity as ŝ (same noise
model, propagation and validity rule). The analyses `overlap` and the joint ablations
(`only_CC_PL_NE`, `only_IF_CA_IR`, rule `IF=1 ∧ CA≥e⁻¹ ∧ IR≥0.80`) quantify how much of the predictive
performance is reconstruction of the simulated label.

v0.4.0 does not change any signal formula.
