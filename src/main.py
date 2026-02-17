"""Entry point: Hydra config, task dispatch, train, save artifacts."""

from __future__ import annotations

from pathlib import Path

from src.logging import init_wandb, save_config
from src.logging.artifacts import config_from_namespace


def get_method(cfg):
    from src.methods import DoRAMethod, RefLoRAWrapMethod, StiefelProjMethod, SVDGaugeMethod, VanillaLoraMethod
    m = getattr(cfg, "method", None)
    if isinstance(m, dict):
        method_name = (m.get("name") or "lora").lower()
    else:
        method_name = (getattr(m, "name", None) or "lora")
        if not isinstance(method_name, str):
            method_name = "lora"
        method_name = method_name.lower()
    method_cfg = cfg
    if "stiefel" in method_name:
        return StiefelProjMethod(method_cfg)
    if "svd" in method_name or "gauge" in method_name:
        return SVDGaugeMethod(method_cfg)
    if "reflora" in method_name:
        return RefLoRAWrapMethod(method_cfg)
    if "dora" in method_name:
        return DoRAMethod(method_cfg)
    return VanillaLoraMethod(method_cfg)


def get_task_setup(cfg):
    """Return (model, tokenizer, train_dataloader, compute_loss_fn) for the selected task."""
    task = getattr(cfg, "task", "synthetic")
    if isinstance(task, str) and "synthetic" in task:
        from src.data.synthetic import get_synthetic_setup
        return get_synthetic_setup(cfg)
    if isinstance(task, str) and "sst2" in task:
        from src.data.glue import get_glue_setup
        return get_glue_setup(cfg, "sst2")
    if isinstance(task, str) and "mrpc" in task:
        from src.data.glue import get_glue_setup
        return get_glue_setup(cfg, "mrpc")
    from src.data.synthetic import get_synthetic_setup
    return get_synthetic_setup(cfg)


def main(cfg=None):
    if cfg is None:
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        config_dir = str(Path(__file__).resolve().parents[1] / "configs")
        with initialize_config_dir(version_base=None, config_dir=config_dir):
            cfg = compose(config_name="main")
            cfg = OmegaConf.to_container(cfg, resolve=True)
            # Reconstruct minimal namespace
            class C:
                pass
            c = C()
            for k, v in cfg.items():
                setattr(c, k, v)
            cfg = c

    run_dir = Path(getattr(cfg, "run_dir", "runs/exp1"))
    exp = getattr(cfg, "exp_name", "exp1")
    task = getattr(cfg, "task", "synthetic")
    method_name = getattr(cfg, "method", "lora")
    if isinstance(method_name, dict):
        method_name = method_name.get("name", "lora")
    elif hasattr(method_name, "name"):
        method_name = method_name.name
    method_name = str(method_name)
    optim = getattr(cfg, "optim", None)
    def _get_opt(key, default):
        if optim is None:
            return getattr(cfg, key, default)
        return optim.get(key, getattr(cfg, key, default)) if isinstance(optim, dict) else getattr(optim, key, getattr(cfg, key, default))
    lr = _get_opt("lr", 1e-4)
    wd = _get_opt("weight_decay", 0.01)
    setattr(cfg, "lr", lr)
    setattr(cfg, "weight_decay", wd)
    seed = getattr(cfg, "seed", 0)
    run_dir = Path(run_dir) / exp / str(task) / str(method_name) / f"{lr}_{wd}_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    save_config(config_from_namespace(cfg), run_dir)
    init_wandb(project=getattr(cfg, "wandb_project", "lora-identifiability"), config=config_from_namespace(cfg), name=run_dir.name)

    base_model, tokenizer, train_dataloader, compute_loss_fn = get_task_setup(cfg)
    task = getattr(cfg, "task", "synthetic")
    is_synthetic = "synthetic" in str(task)
    method = get_method(cfg)
    if is_synthetic:
        model = base_model
    else:
        model = method.build(base_model, tokenizer, cfg)

    from src.train import train
    summary = train(
        model=model,
        train_dataloader=train_dataloader,
        method=method,
        cfg=cfg,
        run_dir=run_dir,
        compute_loss_fn=compute_loss_fn,
        accelerator=None,
    )
    return summary


if __name__ == "__main__":
    import sys
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    config_dir = str(Path(__file__).resolve().parents[1] / "configs")
    overrides = sys.argv[1:] if len(sys.argv) > 1 else []
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name="main", overrides=overrides)
        cfg = OmegaConf.to_container(cfg, resolve=True)

    class C:
        pass
    c = C()
    for k, v in cfg.items():
        setattr(c, k, v)
    main(c)
