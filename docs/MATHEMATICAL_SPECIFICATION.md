# Mathematical specification

## Primary endpoint

For candidate recourse r for instance x and context c, the independent oracle returns Y_A=1 when the intervention is legal, within the individual budget, produces valid post-intervention states with the required frequency, and reaches the desired model outcome with probability at least the prespecified oracle success threshold under execution noise. Evidence variables are not used to define Y_A.

## Evidence vector

z(x,r,c) contains six bounded signals: individual feasibility, causal consistency, data plausibility, nominal effectiveness, cost affordability, and implementation robustness.

## Failure risk

The assurance estimator is trained on the assurance-training split to estimate q(x,r,c)=P(Y_A=0|z). A separate risk-calibration split calibrates q.

## Selective risk control

For a fixed candidate threshold t, the gate releases a recommendation when q<=t. On the independent gate-calibration split, k failures among n released recommendations yield a one-sided exact Clopper-Pearson upper bound U(k,n,delta'). Threshold candidates are fixed from risk-cal before gate-cal is observed. For m candidates, delta'=delta/m. This Bonferroni allocation gives simultaneous confidence of at least 1-delta over all tested thresholds. The gate chooses the certified threshold with the highest observed coverage subject to U<=alpha and the prespecified minimum accepted count.

If no threshold is certified, the primary binary gate releases no recommendation. This is an intended safe outcome rather than a numerical failure.

## Main metrics

NARR = released non-actionable recommendations / released recommendations.

Actionability coverage = released recommendations / candidate recommendations.

Useful recourse coverage = released actionable recommendations / candidate recommendations.

The risk-coverage curve is formed over attainable release sets induced by distinct lower-is-safer score thresholds. Tied scores enter as an atomic group. AURC uses right-endpoint step integration over coverage increments, so an all-actionable ranking has AURC=0 and an all-failure ranking has AURC=1. Alpha conditions are not duplicated.

## Inferential unit

Seeds, models, recourse generators, and alpha values are experimental repetitions/conditions and do not inflate the inferential sample size. The final paired inferential block is the dataset/domain after prespecified within-dataset aggregation.


## Published-method integration
Internal reference generators and adapted gate controls are not claimed as exact paper reproductions. Exact third-party methods are loaded only through strict adapters carrying paper, repository and immutable revision provenance. The confirmatory causal ground truth comes from the six known-SCM primary domains; empirical sklearn domains are distribution-stress diagnostics, not human actionability ground truth.
