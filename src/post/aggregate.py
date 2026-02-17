"""Aggregate all runs: scan summary.json, produce results.csv and results.tex."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def find_summaries(runs_dir: Path) -> list[tuple[Path, dict]]:
    """Find all summary.json under runs_dir and return (path, summary_dict)."""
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
    """Extract exp, task, method, lr, wd, seed from path like runs/exp1/synthetic/lora/1e-4_0.01_0."""
    rel = p.relative_to(runs_dir).parts
    if len(rel) < 4:
        return {}
    exp_name, task, method = rel[0], rel[1], rel[2]
    run_folder = rel[3]
    parts = run_folder.split("_")
    lr = parts[0] if len(parts) > 0 else ""
    wd = parts[1] if len(parts) > 1 else ""
    seed = parts[2] if len(parts) > 2 else ""
    return {"exp_name": exp_name, "task": task, "method": method, "lr": lr, "wd": wd, "seed": seed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", type=str, default="runs")
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--tex", action="store_true", help="Also write results.tex")
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir or runs_dir)

    rows = []
    for path, data in find_summaries(runs_dir):
        meta = path_to_meta(path, runs_dir)
        row = {**meta, **data}
        row["run_path"] = str(path.parent)
        rows.append(row)

    if not rows:
        print("No summary.json found under", runs_dir)
        return
    df = pd.DataFrame(rows)
    out_path = out_dir / "results.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print("Wrote", out_path)

    if args.tex:
        tex_path = out_dir / "results.tex"
        with open(tex_path, "w") as f:
            f.write(df.to_latex(index=False))
        print("Wrote", tex_path)


if __name__ == "__main__":
    main()
