# Code Ocean

Capsule: <https://codeocean.com/capsule/6275919> — version 1 (DOI 10.24433/CO.1847631.v1) archives the
v0.3.4 code of the original submission; version 2 archives this v0.4.0 code (the revision).

## Reproducible Run (DEMO)

The capsule's `run` script calls `code_ocean/run.sh`, which executes `code_ocean/run_demo.sh`:

```bash
python scripts/run_revision.py --profile demo --output-dir /results/saa_demo_v040
```

This is the **minimal end-to-end DEMO of the v0.4.0 revision protocol** (CPU, a few minutes). It exercises
every stage of the FULL at toy scale — main run (shards + merge), gate-cal scaling, Monte Carlo study,
post-execution analyses and paper artifacts — and writes everything under `/results/saa_demo_v040`.
Success: `/results/saa_demo_v040/RUN_STATUS.json` contains `"verdict": "SUCCESS"`; progress is in
`/results/saa_demo_v040/progress.log`. The DEMO verifies installation and the workflow; it does **not**
produce the publication results.

## FULL (publication run)

```bash
bash code_ocean/run_full.sh            # = run_revision.py --profile full --seeds 30 --output-dir /results
```

The FULL (900 dataset-model-seed blocks, seeds 1–30, gate-cal scaling, Monte Carlo study, analyses and
artifacts) needs about 2 days on 20 CPU cores with a CUDA GPU and about 60 GB of disk; it is resumable by
re-running the same command. See `docs/REPRODUCING_REVISION.md`.

The consolidated outputs of the FULL run reported in the article (verdict file, paper values, tables,
figures, analysis summaries and manifests) are included in the capsule under
`/data/full_v040_results/`; the complete per-candidate FULL outputs (tens of GB) are archived separately.

## Dependencies

Use only the project-root `requirements.txt` (Python 3.10–3.12, because the pinned `reachml==0.2.0a1`
declares `<3.13`). The DEMO runs on CPU; a CUDA-enabled PyTorch build is used by the FULL when available.
