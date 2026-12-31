"""Worker 2: Off-Policy DPO baseline on execution-filtered base 3B rollouts."""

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


def run_dpo(
    cfg: RunConfig,
    auto_resume: bool = True,
    max_steps_override: int | None = None,
) -> Path:
    from trl import DPOConfig, DPOTrainer

    try:
        from unsloth import PatchDPOTrainer

        PatchDPOTrainer()
    except ImportError:
        pass

    bundle_dir = cfg.data.resolve_bundle_dir()
    train_path = bundle_dir / cfg.training.get("dataset_split", "dpo_train.jsonl")
    val_path = bundle_dir / "eval_val_150.jsonl"

    init_wandb(cfg)
    model, tokenizer = load_model_and_tokenizer(cfg, enable_vllm=False)

    raw_train = load_jsonl_records(train_path)
    dpo_rows = [
        {
            "prompt": tokenizer.apply_chat_template(
                row["prompt"], tokenize=False, add_generation_prompt=True
            ),
            "chosen": row["chosen"][0]["content"],
            "rejected": row["rejected"][0]["content"],
        }
        for row in raw_train
    ]
    train_ds = Dataset.from_list(dpo_rows)
    val_records = load_jsonl_records(val_path) if val_path.exists() else []

    out_dir = cfg.run_output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_mgr = HFCheckpointSyncManager(repo_id=cfg.checkpointing.hf_checkpoint_repo, run_id=cfg.run_id)
    resume_ckpt = sync_mgr.resolve_resume_checkpoint(out_dir) if auto_resume else None

    t_cfg = dict(cfg.training)
    dpo_kwargs = filter_supported_kwargs(
        DPOConfig,
        {
            "output_dir": str(out_dir),
            "beta": float(t_cfg.get("beta", 0.1)),
            "loss_type": t_cfg.get("loss_type", "sigmoid"),
            "num_train_epochs": t_cfg.get("num_train_epochs", 2),
            "max_steps": max_steps_override if max_steps_override is not None else t_cfg.get("max_steps", -1),
            "per_device_train_batch_size": t_cfg.get("per_device_train_batch_size", 1),
            "gradient_accumulation_steps": t_cfg.get("gradient_accumulation_steps", 16),
            "learning_rate": float(t_cfg.get("learning_rate", 3e-5)),
            "warmup_ratio": float(t_cfg.get("warmup_ratio", 0.05)),
            "lr_scheduler_type": t_cfg.get("lr_scheduler_type", "cosine"),
            "max_prompt_length": int(t_cfg.get("max_prompt_length", 1280)),
            "max_length": int(t_cfg.get("max_length", 1920)),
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
        },
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # PEFT implicit reference saves ~3GB VRAM on T4
        processing_class=tokenizer,
        train_dataset=train_ds,
        args=DPOConfig(**dpo_kwargs),
        callbacks=[
            build_hf_sync_callback(cfg, sync_mgr),
            build_live_exec_eval_callback(cfg, val_records, bundle_dir, tokenizer),
        ],
    )

    console.print(f"[bold green]Starting DPO ({cfg.run_id}) on {len(train_ds)} preference pairs...[/bold green]")
    trainer.train(resume_from_checkpoint=resume_ckpt)

    final_dir = out_dir / "final_adapter"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    sync_mgr.push_checkpoint(final_dir, trainer.state.global_step, reason="final_adapter")
    return final_dir
