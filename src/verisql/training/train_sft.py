"""Worker 1: Supervised Fine-Tuning (SFT) baseline on execution-verified CoT + SQL traces."""

from __future__ import annotations

from pathlib import Path

from datasets import Dataset
from rich.console import Console

from verisql.config import RunConfig
from verisql.training.callbacks import (
    HFCheckpointSyncManager,
    build_hf_sync_callback,
    build_live_exec_eval_callback,
)
from verisql.training.common import (
    filter_supported_kwargs,
    init_wandb,
    load_jsonl_records,
    load_model_and_tokenizer,
)

console = Console()


def run_sft(
    cfg: RunConfig,
    auto_resume: bool = True,
    max_steps_override: int | None = None,
) -> Path:
    from trl import SFTConfig, SFTTrainer

    bundle_dir = cfg.data.resolve_bundle_dir()
    train_path = bundle_dir / cfg.training.get("dataset_split", "sft_train.jsonl")
    val_path = bundle_dir / "eval_val_150.jsonl"

    init_wandb(cfg)
    model, tokenizer = load_model_and_tokenizer(cfg, enable_vllm=False)

    raw_train = load_jsonl_records(train_path)
    formatted_texts = [
        {
            "text": tokenizer.apply_chat_template(
                row["messages"], tokenize=False, add_generation_prompt=False
            )
        }
        for row in raw_train
    ]
    train_ds = Dataset.from_list(formatted_texts)
    val_records = load_jsonl_records(val_path) if val_path.exists() else []

    out_dir = cfg.run_output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_mgr = HFCheckpointSyncManager(repo_id=cfg.checkpointing.hf_checkpoint_repo, run_id=cfg.run_id)
    resume_ckpt = sync_mgr.resolve_resume_checkpoint(out_dir) if auto_resume else None

    t_cfg = dict(cfg.training)
    sft_kwargs = filter_supported_kwargs(
        SFTConfig,
        {
            "output_dir": str(out_dir),
            "dataset_text_field": "text",
            "max_seq_length": cfg.model.max_seq_length,
            "max_length": cfg.model.max_seq_length,
            "num_train_epochs": t_cfg.get("num_train_epochs", 2),
            "max_steps": max_steps_override if max_steps_override is not None else t_cfg.get("max_steps", -1),
            "per_device_train_batch_size": t_cfg.get("per_device_train_batch_size", 2),
            "gradient_accumulation_steps": t_cfg.get("gradient_accumulation_steps", 8),
            "learning_rate": float(t_cfg.get("learning_rate", 1.5e-4)),
            "warmup_ratio": float(t_cfg.get("warmup_ratio", 0.05)),
            "lr_scheduler_type": t_cfg.get("lr_scheduler_type", "cosine"),
            "max_grad_norm": float(t_cfg.get("max_grad_norm", 0.5)),
            "fp16": bool(t_cfg.get("fp16", True)),
            "bf16": bool(t_cfg.get("bf16", False)),
            "optim": t_cfg.get("optim", "paged_adamw_8bit"),
            "logging_steps": int(t_cfg.get("logging_steps", 10)),
            "save_steps": int(t_cfg.get("save_steps", cfg.checkpointing.save_steps)),
            "save_total_limit": cfg.checkpointing.keep_local_checkpoints,
            "seed": cfg.seed,
            "report_to": "wandb" if cfg.wandb.enabled else "none",
            "run_name": cfg.run_id,
            "packing": False,
        },
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        args=SFTConfig(**sft_kwargs),
        callbacks=[
            build_hf_sync_callback(cfg, sync_mgr),
            build_live_exec_eval_callback(cfg, val_records, bundle_dir, tokenizer),
        ],
    )

    console.print(f"[bold green]Starting SFT ({cfg.run_id}) on {len(train_ds)} examples...[/bold green]")
    trainer.train(resume_from_checkpoint=resume_ckpt)

    final_dir = out_dir / "final_adapter"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    sync_mgr.push_checkpoint(final_dir, trainer.state.global_step, reason="final_adapter")
    return final_dir
