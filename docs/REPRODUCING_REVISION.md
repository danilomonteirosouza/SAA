# Reproducing the v0.4.0 revision results (one command)

All commands run from the repository root. The orchestrator is `scripts/run_revision.py`
(wrappers: `scripts/run_revision.ps1` for Windows PowerShell, `scripts/run_revision.sh` for bash).
It is **resumable**: if interrupted (power loss, Ctrl+C, reboot), run the *same* command again —
completed shards/blocks are skipped and interrupted ones are resumed through the crash-safe
checkpoint journal. It never writes to `results/full` (archived v0.3.4 outputs; a fresh run of the
new code also refuses to delete any completed run of another package version).

## Full publication run (author)

```powershell
.\scripts\run_revision.ps1 --profile full --seeds 30
```
(equivalent: `.venv\Scripts\python.exe scripts\run_revision.py --profile full --seeds 30`; bash:
`scripts/run_revision.sh --profile full --seeds 30`). `--seeds 30` means seeds 1..30, exactly the seeds
of the original FULL. Stages, in order:

| Stage | What | Output | Individual command |
|---|---|---|---|
| `main` | FULL v0.4.0 (10 domains × 3 predictors × 30 seeds = 900 blocks) as parallel shards, then merge | `results/full_v040_shards/` → `results/full_v040/` | `... --stages main` |
| `gatecal` | exploratory gate-cal scaling (6 SCM × 3 × 30; n ∈ {100, 250, 450}) | `results/gatecal_scaling_shards/` → `results/gatecal_scaling/` | `... --stages gatecal` |
| `mc` | Monte Carlo re-evaluation on 54 SCM blocks (seeds 1–3): 512/1024 runs, IR 128, noise ×0.5/×1.5 | `results/mc_stability/` | `... --stages mc` |
| `analyses` | all post-execution analyses (incl. pre/post-patch comparison against `results/full`) | `results/full_v040/revision/` | `... --stages analyses` |
| `artifacts` | `values.tex`, tables, figures for the paper | `results/paper_build_v040/` | `... --stages artifacts` |

Useful options: `--workers N` (parallel shard processes; default `min(12, CPUs−4)`), `--backend
auto|cuda|cpu`, `--output-dir DIR` (base folder; default `results`), `--seeds 1-30` or `--seed-list
1,2,3`, `--mc-seeds 1,2,3`, `--force-analyses`. With a number of seeds other than 30 the
orchestrator writes a derived config to `<out>/effective_configs/` (seeds recorded there and in every
`run_manifest.json`/fingerprint) and marks it as non-publication; the confirmatory test still uses
the six SCM domains.

### Progress and success check
* Live progress: `<out>/progress.log` (one line per finished shard, merge, stage) and per-shard logs
  `<out>/full_v040_shards/<unit>.log` and `<unit>/logs/execution.log`.
* Final verdict: `<out>/RUN_STATUS.json` → `"verdict": "SUCCESS"` (exit code 0). The check requires:
  all configured blocks present in the merged runs, exactly one confirmatory row in
  `statistical_tests.csv`, the MC study reproducing the archived 128-run labels
  (`label_mismatches = 0` and `order_ambiguous_unreproduced = 0`), no analysis in error, and
  `paper_build_v040/generated/values.tex` present.
* MC reproduction detail: the oracle draws one execution-noise column per intervened feature in
  the insertion order of the intervention, whereas `candidate_recourses.csv` stores interventions
  with sorted keys. All generators except `causal_moea_reference` insert keys in ascending order,
  so their candidates are replayed exactly from the CSV. MOEA candidates with two or more
  intervened features are replayed under every key order (`csv/mc_order_replay.csv`); one order
  must reproduce the persisted score and label exactly. In the FULL v0.4.0 run: 129,250
  candidates replayed exactly from the CSV and all 350 order-ambiguous MOEA candidates reproduced
  after restoring the key order (120 needed the reversed order). Persisted labels are never
  affected; the 512/1,024-execution and noise variants use independent streams.
* `paper_build_v040/generated/missing_keys.txt` lists contract keys without value (should be empty
  for the FULL).

### Time and disk (development machine: 20 logical CPUs, RTX 3060 12 GB, 64 GB RAM, Windows)
Pilot blocks with the final v0.4.0 code (CUDA backend): credit_scm/logistic/seed 1 = 260 s
(v0.3.4: 224 s, ×1.16); credit_scm/random_forest/seed 1 = 2 337 s (v0.3.4: 1 853 s, ×1.26, measured while other jobs shared the CPU; 30 % of it is the shift stage, now with 128/32 runs); breast_cancer_real/logistic/seed 1 = 155 s (v0.3.4 log: 813 s);
gate-cal scaling credit_scm/logistic/seed 1 = 415 s (×1.6 of the FULL block, no shift);
MC study, one logistic block (2 400 candidates) = 68 s; DEMO (all stages, CPU) = 77 s.
Stage timings are recorded in `runtime_metrics.csv` (`seconds_generation`, `seconds_baselines`, ...).

| Stage | Sequential block time (estimate) | Wall-clock with 12 workers (estimate) | Disk |
|---|---|---|---|
| `main` (900 blocks) | v0.3.4 took 210.5 h; ×1.15–1.25 → ≈ 240–265 h | ≈ 24–32 h | ≈ 20 GB (shards + merged) |
| `gatecal` (540 blocks) | SCM part of v0.3.4 = 177.5 h; ×1.4–1.6 → ≈ 250–285 h | ≈ 25–35 h | ≈ 16 GB |
| `mc` (54 blocks, 6 workers) | ≈ 4–6 h | ≈ 1 h | < 1 GB |
| `analyses` | — | ≈ 30–60 min | < 1 GB |
| `artifacts` | — | seconds | < 50 MB |

Total ≈ 2–3 days of wall-clock time; reserve **≥ 60 GB** of free disk. Random-forest blocks dominate
(61 % of the v0.3.4 block time; the longest 5-seed shard is ≈ 3.5–4.5 h). After `RUN_STATUS.json`
reports SUCCESS the `*_shards/` folders may be deleted (they are only needed to resume).
Use a new `--output-dir` if you change `--seeds` (shard folders are keyed by seed range).

## Code Ocean / DEMO
```bash
bash code_ocean/run_demo.sh            # = python scripts/run_revision.py --profile demo --output-dir /results/saa_demo_v040
```
The DEMO (`configs/demo_revision.yaml`; CPU; 6 SCM + Iris, 1 predictor, 1 seed, 3 generators,
4 comparators incl. ReachML, toy sample sizes) runs every stage end-to-end in a few minutes and writes
`RUN_STATUS.json`. It accepts the same options (e.g. `--seeds 2`). It is a capsule check, not evidence.
`code_ocean/run_full.sh` runs the 30-seed FULL with outputs under `/results`.

## Without the orchestrator
```bash
python -m saa_xai run --config configs/full.yaml                       # single process (very long)
python -m saa_xai run --config configs/full.yaml --shard-domains credit_scm --shard-models logistic --shard-seeds 1-5 --output-root results/shard_x
python -m saa_xai merge --config configs/full.yaml --output-root results/full_v040 results/shard_*
python -m saa_xai run --config configs/gatecal_scaling.yaml
python -m saa_xai.revision.mc_study --source results/full_v040 --config configs/full.yaml --out results/mc_stability --seeds 1,2,3 --workers 6
python -m saa_xai.revision.run_all --results results/full_v040 --out results/full_v040/revision --config configs/full.yaml \
    --gatecal results/gatecal_scaling --mc results/mc_stability --compare-with results/full
python scripts/build_paper_artifacts.py --analysis results/full_v040/revision --target results/paper_build_v040 --contract ../INTERFACE_RESULTADOS.md
```
`build_paper_artifacts.py` refuses to write into a path containing `overleaf` unless
`--allow-overleaf` is given.
