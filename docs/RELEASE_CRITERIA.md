# Release criteria — v0.3.4

The source archive is released only after `PUBLICATION_READY_SOURCE` and a second post-extraction validation pass.

## Hard blockers

1. All source and validation scripts compile.
2. The full non-integration pytest suite passes.
3. Fresh DEMO and FULL-smoke CLI E2E runs pass in isolated validation subprocesses.
4. Mathematical self-checks pass.
5. Semantic audit passes all source and dynamic predicates; file presence alone is insufficient.
6. No scientific import from Dependable XAI v0.4.7 exists.
7. Oracle labels remain independent of evidence construction.
8. Direct interventions are distinct from descendant state changes; costs/legal checks apply to direct actions.
9. Gate certificates are generator-specific and use unique original instances in gate-cal.
10. Threshold families come from the same generator's independent risk-cal split.
11. Risk model/calibrator is alpha-independent; alpha changes only certification/release policy.
12. Published baseline scores, shifted candidates, and ablation risk models are computed once per dataset-model-seed block and reused across alpha.
13. Zero-release NARR/failure reduction are undefined (`NaN`).
14. AURC obeys attainable tied-score release sets; no-actionable/failure extremes have closed-form tests.
15. The six confirmatory SCMs are hash-locked and contain at least five distinct target-mechanism kinds.
16. Empirical datasets are stress-only and their proxy/context is fit from predictor-train after splitting.
17. Dataset/domain is the inferential block; seeds/models/generators do not inflate inferential N.
18. Shift stress never inherits an ID finite-sample guarantee label.
19. `SAA_full` and every leave-one-evidence-out ablation are emitted.
20. Cross-generator analysis excludes the held-out generator from assurance training/risk calibration and target-calibrates its gate.
21. `reachml_responsiveness_official` is the locked primary comparator in publication FULL.
22. ReachML package version, source revision, and wheel SHA-256 match the publication lock.
23. iCARMA-2026 is never labeled official unless an immutable official source is supplied; the bundled implementation is labeled paper-objective reproduction.
24. Publication FULL has a bounded candidate count and explicit compute budget; over-budget configs fail before execution.
25. SCM Monte-Carlo oracle/robustness uses a vectorized batch path with scalar-equivalence tests.
26. CUDA/CPU fallback is explicit and auditable; CPU does not count as physical CUDA validation.
27. Fresh deletion is restricted to sentinel-owned output roots and refuses protected paths.
28. Release cleanup never deletes `.git`; VCS metadata is archive-excluded only.
29. Publication dependency/budget preflight occurs before output preparation.
30. Resume is bound to configuration fingerprint and repairs incomplete artifacts rather than trusting a checkpoint alone.
31. A dedicated positive-release E2E must produce at least one released SAA decision with a finite certificate.
32. FULL-smoke dynamic audit verifies certificate unit, artifact parseability, threshold provenance, confirmatory contrast count, and stress-arm exclusion.
33. All required CSV/table/figure artifacts are nonempty/parseable as applicable.
34. Wheel build succeeds without dependency resolution.
35. ZIP paths, CRCs, symlinks, and internal SHA-256 manifest are checked.
36. The extracted ZIP reruns pytest, math checks, fresh DEMO, positive-release run, FULL-smoke run, source publication preflight, protocol budget, and dynamic semantic audit with both outputs.
37. Project version metadata is internally consistent.

The expensive scientific FULL run is a research execution. It is protected by its own `RUN_PUBLICATION_READY` preflight, which requires Python 3.10–3.12 and the pinned ReachML package before any output directory is touched.
