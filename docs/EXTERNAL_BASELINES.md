# Published-method comparison and provenance policy

SAA is a post-generation **candidate-release assurance layer**. A recourse generator and an assurance gate solve different tasks, so this repository keeps the two comparison axes separate.

## Gate baselines implemented in-project

Two peer-reviewed ideas are adapted to the candidate-release task:

1. **Recourse Verification / reachable sets (ICLR 2024)** — the implementation checks whether the intervention support proposed by a candidate admits a verified favorable reachable state under this project's finite action set. This is an explicit candidate-release adaptation; it is not presented as the authors' original deployment task.
2. **Feature Responsiveness Scores (ICLR 2025)** — responsiveness is evaluated on the features actually changed by the candidate and converted to a release-risk score. This is also an explicit candidate-release adaptation.

Their output names contain `_adapted_`, and `published_baseline_status.csv` records the adaptation text.

## Recourse-generator diversity

FACE-family, CARE-family, individualized causal-oracle and causal-MOEA generators are transparent reference implementations used to test whether SAA generalizes across heterogeneous candidate generators. They are not named as exact reproductions.

## Exact external paper code

`OfficialPaperRecourseAdapter` is the route for an exact third-party implementation. It rejects an adapter unless provenance contains:

- paper identifier;
- repository/package source;
- immutable revision/version.

This is important for **iCARMA (FAccT 2026)**, which is the recent individualized-actionability generator that should be used as an external generator comparator when an executable implementation and its dependencies are available. The arXiv/FAccT paper describes iCARMA as an amortized extension of CARMA with hard individual-actionability masks and soft per-user actionability weights/priors. A local causal-search approximation is not allowed to appear in outputs under the name `iCARMA`.

The same rule applies to the 2026 Engineering Applications of Artificial Intelligence multi-objective causal actionable-counterfactual method: a family reference can be used for stress diversity, but an exact paper-name comparison requires verified source provenance.

This policy resolves a reproducibility risk: a package must never make a state-of-the-art claim by silently relabeling an approximation as published code.
