"""Shared Unsloth/PEFT model loading, W&B setup, and JSONL dataset utilities."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from rich.console import Console

from verisql.config import RunConfig

console = Console()


def init_wandb(cfg: RunConfig) -> None:
    if not cfg.wandb.enabled:
        os.environ["WANDB_DISABLED"] = "true"
        return
    if not os.environ.get("WANDB_API_KEY"):
        console.print("[yellow]WANDB_API_KEY not set; disabling W&B remote logging.[/yellow]")
        os.environ["WANDB_MODE"] = "offline"
    import wandb

    wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity or None,
        name=cfg.run_id,
        group=cfg.method,
        tags=[cfg.method, cfg.reward.mode, cfg.project_name],
        config=cfg.model_dump(),
        resume="allow",
    )


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset split not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_model_and_tokenizer(cfg: RunConfig, enable_vllm: bool = False) -> tuple[Any, Any]:
    """Load Qwen2.5-Coder-3B-Instruct with Unsloth 4-bit QLoRA (or PEFT fallback)."""
    try:
        from unsloth import FastLanguageModel, PatchFastRL

        if enable_vllm:
            PatchFastRL("GRPO", FastLanguageModel)

        load_kwargs: dict[str, Any] = {
            "model_name": cfg.model.base_model,
            "max_seq_length": cfg.model.max_seq_length,
            "load_in_4bit": cfg.model.load_in_4bit,
            "dtype": None,  # Auto-selects fp16 on Turing T4
        }
        if enable_vllm and cfg.model.fast_inference:
            load_kwargs["fast_inference"] = True
            load_kwargs["max_lora_rank"] = cfg.model.lora_rank
            load_kwargs["gpu_memory_utilization"] = cfg.model.gpu_memory_utilization

        model, tokenizer = FastLanguageModel.from_pretrained(**load_kwargs)
        model = FastLanguageModel.get_peft_model(
            model,
            r=cfg.model.lora_rank,
            lora_alpha=cfg.model.lora_alpha,
            lora_dropout=cfg.model.lora_dropout,
            target_modules=cfg.model.target_modules,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=cfg.seed,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return model, tokenizer
    except ImportError:
        console.print("[yellow]Unsloth not installed; falling back to transformers + PEFT 4-bit.[/yellow]")
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=cfg.model.load_in_4bit,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        tokenizer = AutoTokenizer.from_pretrained(cfg.model.eval_base_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model.eval_base_model,
            quantization_config=bnb_cfg,
            device_map="auto",
            torch_dtype=torch.float16,
        )
        model = prepare_model_for_kbit_training(model)
        lora_cfg = LoraConfig(
            r=cfg.model.lora_rank,
            lora_alpha=cfg.model.lora_alpha,
            lora_dropout=cfg.model.lora_dropout,
            target_modules=cfg.model.target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        return model, tokenizer


def filter_supported_kwargs(cls: type[Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter keyword arguments against dataclass fields for cross-version TRL compatibility."""
    fields = getattr(cls, "__dataclass_fields__", None)
    if not fields:
        return kwargs
    return {k: v for k, v in kwargs.items() if k in fields}
