"""Save config and run artifacts to run dir."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def save_config(config: dict[str, Any], run_dir: Path) -> None:
    """Write config.yaml (as JSON for simplicity; can switch to yaml.dump if needed)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "config.yaml"
    with open(path, "w") as f:
        json.dump(config, f, indent=2)


def config_from_namespace(cfg: Any) -> dict[str, Any]:
    """Convert Hydra/namespace config to serializable dict."""
    if hasattr(cfg, "__dict__"):
        return {k: _to_serializable(v) for k, v in vars(cfg).items()}
    if isinstance(cfg, dict):
        return {k: _to_serializable(v) for k, v in cfg.items()}
    return {"config": str(cfg)}


def _to_serializable(x: Any) -> Any:
    if isinstance(x, (int, float, str, bool, type(None))):
        return x
    if isinstance(x, (list, tuple)):
        return [_to_serializable(v) for v in x]
    if isinstance(x, dict):
        return {k: _to_serializable(v) for k, v in x.items()}
    return str(x)
