"""CSV and summary.json logger for each run."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


class CSVLogger:
    """Append scalars to scalars.csv and write summary.json at end."""

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.scalars_path = self.run_dir / "scalars.csv"
        self.summary_path = self.run_dir / "summary.json"
        self._header_written = False
        self._summary: dict[str, Any] = {}

    def log(self, step: int, loss: float, fail_flag: bool = False, **scalars: float | bool) -> None:
        row = {"step": step, "loss": loss, "fail_flag": fail_flag, **{k: v for k, v in scalars.items() if isinstance(v, (int, float, bool))}}
        with open(self.scalars_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not self._header_written:
                w.writeheader()
                self._header_written = True
            w.writerow(row)

    def mark_fail(self, step: int, reason: str) -> None:
        self._summary["fail"] = True
        self._summary["fail_reason"] = reason
        self._summary["fail_step"] = step

    def set_summary(self, **kwargs: Any) -> None:
        self._summary.update(kwargs)

    def write_summary(self) -> None:
        with open(self.summary_path, "w") as f:
            json.dump(self._summary, f, indent=2)
