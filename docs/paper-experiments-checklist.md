# Paper experiments checklist

Run/test checklist to produce all experiments and figures for the LoRA identifiability paper.

---

## 1. Setup

- Create venv and install:
  ```bash
  python3 -m venv .venv
  .venv/bin/pip install -e .
  ```
- Sanity check (short run):
  ```bash
  PYTHONPATH=. .venv/bin/python -m src.main task=synthetic method=lora max_steps=50 log_every=10
  ```

---

## 2. Exp-1 — Synthetic (mechanism lab)

- **Methods:** `lora`, `stiefel_proj`, `reflora` (optionally `dora`, `svd_gauge`).
- **Sweep:** lr ∈ {1e-4, 3e-4, 1e-3}, wd ∈ {0, 0.01, 0.1}, seed ∈ {0..9}.
- **Commands (example):**
  ```bash
  ./scripts/run_sweep.sh synthetic lora
  ./scripts/run_sweep.sh synthetic stiefel_proj
  ./scripts/run_sweep.sh synthetic reflora
  ```
- **Expected:** erank ~ r for geometry methods; κ and imbalance bounded; vanilla can collapse.

---

## 3. Exp-1 — Init stress (collinear B)

- Same synthetic task with **init_b_collinear=true**.
- Run vanilla lora vs stiefel_proj (same seeds, e.g. 5–10).
- **Command (example):**
  ```bash
  python -m src.main task=synthetic method=lora init_b_collinear=true seed=0
  # repeat for seed=1,2,...; then same with method=stiefel_proj
  ```
- **Expected:** Vanilla fail/collapse more; Stiefel stable.

---

## 4. Exp-2 — Tiny NLP (SST-2, MRPC)

- **Tasks:** `sst2`, `mrpc` (small BERT per `configs/task/`).
- **Methods:** `lora`, `stiefel_proj` (optionally `dora`, `reflora`).
- **Sweep:** lr × wd × seed (e.g. 3×3×10).
- **Commands (example):**
  ```bash
  ./scripts/run_sweep.sh sst2 lora
  ./scripts/run_sweep.sh sst2 stiefel_proj
  ./scripts/run_sweep.sh mrpc lora
  ./scripts/run_sweep.sh mrpc stiefel_proj
  ```
- **Expected:** Fail-rate heatmaps; metric boxplots; mechanism alignment (fail runs: κ↑, erank↓).

---

## 5. Exp-3 — Fail-loudly bridge

- Same NLP task; **high LR + low WD** (e.g. lr=1e-3, wd=0); **≥30 seeds**.
- **Command (example):**
  ```bash
  ./scripts/run_sweep.sh sst2 lora 1e-3 0.0 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29
  ./scripts/run_sweep.sh sst2 stiefel_proj 1e-3 0.0 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29
  ```
- **Expected:** Histogram ‖ΔW‖_F (bimodality for vanilla); phase plot ‖ΔW‖_F vs κ; geometry reduces large-magnitude basin.

---

## 6. Ablations

- **Stiefel frequency:** `method=stiefel_proj` with `method.stiefel_every=1`, `10`, `50`, `-1` (override in config or CLI).
- **Rank r:** Sweep `r=2,4,8,16` for lora vs stiefel_proj (synthetic or sst2).
- **Init stress:** Covered in step 3; optionally add “B orthonormal” init if implemented.

---

## 7. Post-process (figures and tables)

- Aggregate:
  ```bash
  python -m src.post.aggregate --runs_dir runs --out_dir runs --tex
  ```
- Curves:
  ```bash
  python -m src.post.plot_curves --runs_dir runs --out_dir figures
  ```
- Heatmaps:
  ```bash
  python -m src.post.plot_heatmaps --runs_dir runs --out_dir figures
  ```
- Scatter:
  ```bash
  python -m src.post.plot_scatter --runs_dir runs --out_dir figures
  ```

---

## 8. Paper checklist (definition of done)

- [ ] **results.csv** (and optionally results.tex) with fail_rate and final metric for ≥3 methods.
- [ ] **Fig-1:** erank(ΔW) vs step (median ± IQR per method).
- [ ] **Fig-2:** κ(BᵀB) vs step (median ± IQR).
- [ ] **Fig-3:** Scatter fail vs non-fail (κ_G vs ‖ΔW‖_F or ε_ortho).
- [ ] **Fig-4:** Heatmap fail-rate by LR×WD for ≥2 methods.
- [ ] **Synthetic + init_b_collinear:** Vanilla fail/collapse vs Stiefel stable (table or 2×2 panel).

---

## Reference: single-run overrides

Override any config from the CLI, e.g.:

```bash
python -m src.main task=sst2 method=stiefel_proj optim.lr=1e-4 optim.weight_decay=0.01 seed=0 max_steps=500
```

Common overrides: `task`, `method`, `optim.lr`, `optim.weight_decay`, `seed`, `max_steps`, `log_every`, `init_b_collinear`, `method.stiefel_every`, `r`.
