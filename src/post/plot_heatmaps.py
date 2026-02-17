"""Heatmap fail-rate by LR × WD per method."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def find_summaries(runs_dir: Path) -> list[tuple[Path, dict]]:
    out = []
    for p in runs_dir.rglob("summary.json"):
        try:
            with open(p) as f:
                data = json.load(f)
            out.append((p, data))
        except Exception:
            pass
    return out


def path_to_meta(p: Path, runs_dir: Path) -> dict:
    rel = p.relative_to(runs_dir).parts
    if len(rel) < 4:
        return {}
    method = rel[2]
    run_folder = rel[3]
    parts = run_folder.split("_")
    lr = parts[0] if len(parts) > 0 else ""
    wd = parts[1] if len(parts) > 1 else ""
    return {"method": method, "lr": lr, "wd": wd, "fail": p.with_name("summary.json").exists()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", type=str, default="runs")
    parser.add_argument("--out_dir", type=str, default="figures")
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for path, data in find_summaries(runs_dir):
        rel = path.relative_to(runs_dir).parts
        if len(rel) < 4:
            continue
        method = rel[2]
        run_folder = rel[3]
        parts = run_folder.split("_")
        lr_s = parts[0] if len(parts) > 0 else ""
        wd_s = parts[1] if len(parts) > 1 else ""
        try:
            lr = float(lr_s)
            wd = float(wd_s)
        except Exception:
            continue
        fail = data.get("fail", False)
        rows.append({"method": method, "lr": lr, "wd": wd, "fail": int(fail)})

    if not rows:
        print("No runs found")
        return
    df = pd.DataFrame(rows)
    for method in df["method"].unique():
        sub = df[df["method"] == method]
        pivot = sub.pivot_table(values="fail", index="wd", columns="lr", aggfunc="mean")
        if pivot.empty:
            continue
        fig, ax = plt.subplots()
        im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=1)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([str(x) for x in pivot.columns])
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([str(x) for x in pivot.index])
        ax.set_xlabel("Learning rate")
        ax.set_ylabel("Weight decay")
        ax.set_title(f"Fail rate — {method}")
        plt.colorbar(im, ax=ax, label="Fail rate")
        fig.savefig(out_dir / f"heatmap_fail_{method}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("Wrote", out_dir / f"heatmap_fail_{method}.png")


if __name__ == "__main__":
    main()
