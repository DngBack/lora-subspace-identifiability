"""GLUE (SST-2, MRPC) setup with BERT-tiny / small model + LoRA."""

from __future__ import annotations

from typing import Any, Callable

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def get_glue_setup(cfg: Any, dataset_name: str = "sst2") -> tuple[Any, Any, DataLoader, Callable]:
    """Return (base_model, tokenizer, train_dataloader, compute_loss_fn)."""
    model_name = getattr(cfg, "model_name", "praisonai/Mini-Bert-Layer2")
    max_length = getattr(cfg, "max_length", 128)
    batch_size = getattr(cfg, "batch_size", 16)
    seed = getattr(cfg, "seed", 0)
    num_labels = 2
    if dataset_name == "sst2":
        ds = load_dataset("glue", "sst2", split="train")
    else:
        ds = load_dataset("glue", "mrpc", split="train")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base_model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

    text_key = "sentence" if dataset_name == "sst2" else "sentence1"
    text_key2 = None if dataset_name == "sst2" else "sentence2"
    label_key = "label"

    def tokenize(ex):
        if text_key2:
            return tokenizer(
                ex[text_key],
                ex[text_key2],
                truncation=True,
                max_length=max_length,
                padding="max_length",
            )
        return tokenizer(
            ex[text_key],
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )

    def add_labels(ex):
        ex["labels"] = ex[label_key]
        return ex

    ds = ds.map(tokenize, batched=True, remove_columns=ds.column_names)
    ds = ds.map(add_labels, batched=True)
    ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    train_dataloader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model = base_model.to(device)

    def compute_loss(mod, batch):
        batch = {k: v.to(device) for k, v in batch.items()}
        out = mod(**batch)
        return out.loss

    return base_model, tokenizer, train_dataloader, compute_loss
