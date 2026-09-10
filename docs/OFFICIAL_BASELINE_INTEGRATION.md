# Published-method integration policy

The project distinguishes three categories and records them in `published_baseline_status.csv`:

1. **Official authors' computation with an explicit SAA mapping.** `reachml_responsiveness_official` uses the pinned authors' `reachml==0.2.0a1` `ResponsivenessScorer`. SAA maps per-feature responsiveness to a candidate-release score over direct changed features; that mapping is ours and is disclosed.
2. **Transparent paper-concept adaptation/reference.** Internal Recourse Verification/FRS candidate-release controls, FACE-family, CARE-family, and causal-MOEA reference generators are not called exact paper code.
3. **Strict external official adapter.** `OfficialPaperRecourseAdapter` and `OfficialPaperGateScorerAdapter` require paper, repository, and immutable revision. Branch aliases are rejected.

The ReachML lock is in `configs/publication_dependency_lock.yaml` and contains package version, immutable source revision, and the PyPI wheel SHA-256. `configs/full.yaml` cannot pass source publication preflight without the locked official responsiveness comparator.

## iCARMA 2026

At the review cutoff used for v0.3.4, no verified official public repository link for the FAccT 2026 iCARMA implementation was identified. The bundled `icarma_objective_reproduction_2026` therefore reproduces the individualized hard-actionability + soft preference/cost objective and is marked `paper_objective_reproduction_not_official_code`. It is not the authors' amortized neural implementation and must not be described as such.

If official iCARMA code becomes available, it can be pinned through `OfficialPaperRecourseAdapter`; no change to SAA mathematics is required.
