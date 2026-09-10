# Code Ocean

The safe default `code_ocean/run.sh` executes the **minimal end-to-end DEMO** using `configs/code_ocean_demo.yaml` and writes all generated artifacts under `/results/saa_demo`. It uses one domain, one model, one seed, one generator, one baseline, five candidate instances per non-training split, no cross-generator experiment, and no distribution shift. It is intended only to verify the capsule with a very small hardware budget; it does not produce publication results.

Use `code_ocean/run_full.sh` for the locked **30-seed publication FULL** using `configs/code_ocean.yaml`. The FULL writes under `/results/saa_full` and runs publication preflight plus protocol-cost checks before the experiment.

Outputs below either root are:
- `csv/` — quantitative CSV source of truth
- `figures/` — PDF/PNG figures
- `tables/` — CSV/LaTeX tables
- `logs/` — execution logs
- `checkpoints/` — resumable checkpoints
- `manifests/` — scientific/runtime manifests

The DEMO and FULL use the same execution pipeline. DEMO reduces scale and optional analyses only; it is not a substitute for FULL evidence.
## Dependencies

Use only the project-root `requirements.txt` for DEMO, FULL, tests, validation, and packaging:

```bash
pip install -r requirements.txt
```

Do not create or use a second publication requirements file. FULL requires Python 3.10–3.12 because the pinned `reachml==0.2.0a1` package is part of the single dependency file. For GPU execution, the installed PyTorch wheel must expose CUDA on the Code Ocean GPU runtime.


## Forced CUDA FULL

To require a physical CUDA runtime and refuse silent CPU fallback, run from the project root:

```bash
python -m saa_xai run --config configs/code_ocean.yaml --backend cuda
```

The execution trace is stored under `/results/saa_full/logs/execution.log` and `/results/saa_full/logs/events.jsonl`.
