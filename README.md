# lora-subspace-identifiability

LoRA as Subspace Learning with Identifiability: measurement harness, methods (Vanilla LoRA, DoRA, Stiefel, SVD gauge, RefLoRA), synthetic + NLP tasks, and post-processing for paper figures.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
```

## Run

Single run (synthetic, LoRA, 20 steps):

```bash
PYTHONPATH=. python3 -m src.main task=synthetic method=lora max_steps=20 log_every=5
```

Override config: `task=sst2`, `method=stiefel_proj`, `optim.lr=1e-4`, `optim.weight_decay=0.01`, `seed=0`.

Sweep (script):

```bash
./scripts/run_sweep.sh synthetic lora
# Or: ./scripts/run_sweep.sh sst2 stiefel_proj 1e-4,3e-4 0,0.01 0,1,2
```

## Post-processing

```bash
python3 -m src.post.aggregate --runs_dir runs --out_dir runs
python3 -m src.post.plot_curves --runs_dir runs --out_dir figures
python3 -m src.post.plot_heatmaps --runs_dir runs --out_dir figures
python3 -m src.post.plot_scatter --runs_dir runs --out_dir figures
```

## Structure

- `configs/` — Hydra task/method/sweep configs
- `src/metrics/` — erank, κ(BᵀB), ortho error, fail detector, LoRA introspection
- `src/methods/` — Vanilla LoRA, DoRA, Stiefel projection, SVD gauge, RefLoRA wrap
- `src/train/` — training loop, trainer
- `src/data/` — synthetic regression, GLUE (SST-2, MRPC)
- `src/logging/` — CSV, wandb, artifacts
- `src/post/` — aggregate, plot curves/heatmaps/scatter
- `runs/` — per-run outputs (config.yaml, scalars.csv, summary.json)
