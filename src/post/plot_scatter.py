"""Scatter: (κ_G, ‖ΔW‖_F) or (κ_G, ε_ortho) colored by fail vs non-fail."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def load_run_metrics(runs_dir: Path) -> pd.DataFrame:
    """Per run: take last row of scalars + summary fail flag."""
    rows = []
    for summary_path in runs_dir.rglob("summary.json"):
        try:
            with open(summary_path) as f:
                summary = json.load(f)
        except Exception:
            continue
        run_dir = summary_path.parent
        scalars_path = run_dir / "scalars.csv"
        if not scalars_path.exists():
            continue
        try:
            df = pd.read_csv(scalars_path)
        except Exception:
            continue
        if df.empty:
            continue
        last = df.iloc[-1]
        rel = run_dir.relative_to(runs_dir).parts
        method = rel[2] if len(rel) > 2 else "unknown"
        rows.append({
            "method": method,
            "run_id": str(run_dir),
            "fail": summary.get("fail", False),
            "kappa_max": summary.get("max_kappa", last.get("kappa_max", last.get("kappa_median", 0))),
            "kappa_median": last.get("kappa_median", 0),
            "ortho_err_median": last.get("ortho_err_median", 0),
            "deltaW_fro_median": last.get("deltaW_fro_median", 0),
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", type=str, default="runs")
    parser.add_argument("--out_dir", type=str, default="figures")
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_run_metrics(runs_dir)
    if df.empty:
        print("No runs with scalars + summary found")
        return

    fig, ax = plt.subplots()
    for fail_val, label in [(True, "fail"), (False, "ok")]:
        sub = df[df["fail"] == fail_val]
        if sub.empty:
            continue
        ax.scatter(
            sub["kappa_median"],
            sub["deltaW_fro_median"],
            alpha=0.6,
            label=label,
            s=30,
        )
    ax.set_xlabel("κ(BᵀB) median")
    ax.set_ylabel("‖ΔW‖_F median")
    ax.set_title("Run-level: κ vs ‖ΔW‖_F (fail vs non-fail)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(out_dir / "scatter_fail.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Wrote", out_dir / "scatter_fail.png")

    fig2, ax2 = plt.subplots()
    for fail_val, label in [(True, "fail"), (False, "ok")]:
        sub = df[df["fail"] == fail_val]
        if sub.empty:
            continue
        ax2.scatter(sub["kappa_median"], sub["ortho_err_median"], alpha=0.6, label=label, s=30)
    ax2.set_xlabel("κ(BᵀB) median")
    ax2.set_ylabel("Ortho error ∥BᵀB−I∥_F")
    ax2.set_title("Run-level: κ vs ε_ortho (fail vs non-fail)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig2.savefig(out_dir / "scatter_fail_ortho.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print("Wrote", out_dir / "scatter_fail_ortho.png")


if __name__ == "__main__":
    main()
