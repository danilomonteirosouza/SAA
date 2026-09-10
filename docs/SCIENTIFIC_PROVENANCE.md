# Scientific provenance

This repository is a new scientific implementation of Selective Actionability Assurance (SAA).

The prior `dependable_xai_cuda_native_v047` project was inspected only for operational engineering patterns that had already proved useful in long experiments: explicit runtime resolution, CPU fallback, structured logging, atomic persistence, checkpoints, resume semantics, manifests, CLI organization, and release validation.

No scientific or mathematical component from that project is reused here. In particular, this project does not import or copy its fault models, explanation signals, risk equations, calibration equations, gate equations, thresholds, metrics, statistical routines, baselines, or experimental logic.

The SAA mathematics is implemented from the methodology defined for this project: independent SCM interventional oracle, actionability evidence, failure-risk estimation, separate risk calibration, simultaneous finite-sample gate certification, selective release, actionability risk-coverage evaluation, cross-generator testing, and dataset-block inference.
