"""Plot erank, kappa, imbalance vs step (median ± IQR per method)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def load_scalars(runs_dir: Path) -> pd.DataFrame:
    """Load all scalars.csv under runs_dir with run identifier."""
    rows = []
    for p in runs_dir.rglob("scalars.csv"):
        try:
            df = pd.read_csv(p)
            rel = p.relative_to(runs_dir)
            parts = rel.parts
            method = parts[2] if len(parts) > 2 else "unknown"
            run_id = str(rel.parent)
            df["method"] = method
            df["run_id"] = run_id
            rows.append(df)
        except Exception:
            pass
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", type=str, default="runs")
    parser.add_argument("--out_dir", type=str, default="figures")
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_scalars(runs_dir)
    if df.empty:
        print("No scalars.csv found")
        return

    for metric, title in [
        ("erank_median", "Effective rank (median over layers)"),
        ("kappa_median", "κ(BᵀB) median"),
        ("rho_AB_median", "Imbalance ∥A∥_F / ∥B∥_F"),
        ("ortho_err_median", "Orthogonality error ∥BᵀB−I∥_F"),
    ]:
        if metric not in df.columns:
            continue
        fig, ax = plt.subplots()
        for method in df["method"].unique():
            sub = df[df["method"] == method]
            steps = sub.groupby("step")[metric]
            med = steps.median()
            q1 = steps.quantile(0.25)
            q3 = steps.quantile(0.75)
            ax.plot(med.index, med.values, label=method)
            ax.fill_between(med.index, q1.values, q3.values, alpha=0.2)
        ax.set_xlabel("Step")
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.savefig(out_dir / f"curves_{metric}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("Wrote", out_dir / f"curves_{metric}.png")


if __name__ == "__main__":
    main()
