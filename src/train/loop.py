"""Training loop with post_step hook and metric logging."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from src.logging import CSVLogger, log_to_wandb
from src.metrics import FailDetector, collect


def run_loop(
    model: Any,
    train_dataloader: Any,
    optimizer: Any,
    method: Any,
    cfg: Any,
    run_dir: Path,
    compute_loss_fn: Callable[[Any, Any], Any],
    accelerator: Any | None = None,
) -> dict[str, Any]:
    """Run training; call method.post_step each step; log metrics every log_every; detect fail."""
    log_every = getattr(cfg, "log_every", 10)
    max_steps = getattr(cfg, "max_steps", None)
    fail_detector = FailDetector(
        window_size=getattr(cfg, "fail_window", 200),
        loss_explode_mult=getattr(cfg, "loss_explode_mult", 10.0),
    )
    logger = CSVLogger(run_dir)
    summary = {"fail": False, "fail_reason": "", "final_loss": None, "max_kappa": None, "final_erank": None}

    if accelerator is not None:
        model, train_dataloader, optimizer = accelerator.prepare(model, train_dataloader, optimizer)

    model.train()
    step = 0
    for batch in train_dataloader:
        if max_steps is not None and step >= max_steps:
            break
        loss = compute_loss_fn(model, batch)
        if accelerator is not None:
            accelerator.backward(loss)
        else:
            loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        method.post_step(model, step)

        triggered, reason = fail_detector.triggered(loss, model)
        if triggered:
            logger.mark_fail(step, reason)
            summary["fail"] = True
            summary["fail_reason"] = reason
            logger.log(step=step, loss=loss.item(), fail_flag=True)
            break

        if step % log_every == 0:
            stats = collect(model)
            logger.log(
                step=step,
                loss=loss.item(),
                fail_flag=False,
                **stats,
            )
            log_to_wandb(step, loss.item(), **stats)
            summary["max_kappa"] = stats.get("kappa_max", summary.get("max_kappa"))
            summary["final_erank"] = stats.get("erank_median", summary.get("final_erank"))

        summary["final_loss"] = loss.item()
        step += 1

    logger.set_summary(**summary)
    logger.write_summary()
    return summary
