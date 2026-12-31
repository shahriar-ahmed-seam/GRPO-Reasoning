"""Workers 3-5: Execution-verified GRPO / Dr.GRPO / DAPO post-training with live SQLite rewards."""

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
from verisql.verifier.rewards import make_trl_reward_funcs

console = Console()


def run_grpo(
    cfg: RunConfig,
    auto_resume: bool = True,
    max_steps_override: int | None = None,
) -> Path:
    from trl import GRPOConfig, GRPOTrainer

    bundle_dir = cfg.data.resolve_bundle_dir()
    train_path = bundle_dir / cfg.training.get("dataset_split", "grpo_train.jsonl")
    val_path = bundle_dir / "eval_val_150.jsonl"

    init_wandb(cfg)
    use_vllm = bool(cfg.training.get("use_vllm", True))
    model, tokenizer = load_model_and_tokenizer(cfg, enable_vllm=use_vllm)

    raw_train = load_jsonl_records(train_path)
    t_cfg = dict(cfg.training)
    max_prompt_len = int(t_cfg.get("max_prompt_length", 2048))
    max_comp_len = int(t_cfg.get("max_completion_length", 768))
    # Guarantee prompt + completion <= max_seq_length so vLLM never raises VLLMValidationError or clips
    safe_prompt_cap = min(max_prompt_len, max(cfg.model.max_seq_length - max_comp_len - 32, 512))

    # Keep metadata columns needed by verisql_execution_reward (**kwargs forwarded by TRL GRPOTrainer)
    rl_rows = []
    skipped_long = 0
    for row in raw_train:
        prompt_text = tokenizer.apply_chat_template(
            row["prompt"], tokenize=False, add_generation_prompt=True
        )
        if len(tokenizer.encode(prompt_text, add_special_tokens=False)) > safe_prompt_cap:
            skipped_long += 1
            continue
        rl_rows.append(
            {
                "prompt": row["prompt"],
                "db_rel_path": row["db_rel_path"],
                "allowed_tables": row["allowed_tables"],
                "gold_signature": row["gold_signature"],
            }
        )
    if skipped_long:
        console.print(
            f"[yellow]Filtered out {skipped_long}/{len(raw_train)} prompts exceeding "
            f"{safe_prompt_cap} tokens (keeping {len(rl_rows)}).[/yellow]"
        )
    train_ds = Dataset.from_list(rl_rows)
    val_records = load_jsonl_records(val_path) if val_path.exists() else []

    out_dir = cfg.run_output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_mgr = HFCheckpointSyncManager(repo_id=cfg.checkpointing.hf_checkpoint_repo, run_id=cfg.run_id)
    resume_ckpt = sync_mgr.resolve_resume_checkpoint(out_dir) if auto_resume else None

    reward_funcs, reward_engine = make_trl_reward_funcs(cfg, db_root=bundle_dir)
    grpo_raw_kwargs = {
        "output_dir": str(out_dir),
        "loss_type": t_cfg.get("loss_type", "dr_grpo"),
        "beta": float(t_cfg.get("beta", 0.001)),
        "scale_rewards": t_cfg.get("scale_rewards", False),
        "epsilon": float(t_cfg.get("epsilon", 0.2)),
        "epsilon_high": float(t_cfg["epsilon_high"]) if "epsilon_high" in t_cfg else None,
        "num_generations": int(t_cfg.get("num_generations", 6)),
        "per_device_train_batch_size": int(t_cfg.get("per_device_train_batch_size", 1)),
        "gradient_accumulation_steps": int(t_cfg.get("gradient_accumulation_steps", 8)),
        "max_prompt_length": int(t_cfg.get("max_prompt_length", 1280)),
        "max_completion_length": int(t_cfg.get("max_completion_length", 640)),
        "temperature": float(t_cfg.get("temperature", 0.8)),
        "top_p": float(t_cfg.get("top_p", 0.95)),
        "top_k": int(t_cfg.get("top_k", 512)),
        "learning_rate": float(t_cfg.get("learning_rate", 5e-6)),
        "warmup_ratio": float(t_cfg.get("warmup_ratio", 0.05)),
        "lr_scheduler_type": t_cfg.get("lr_scheduler_type", "cosine"),
        "max_steps": max_steps_override if max_steps_override is not None else int(t_cfg.get("max_steps", 900)),
        "max_grad_norm": float(t_cfg.get("max_grad_norm", 0.5)),
        "fp16": bool(t_cfg.get("fp16", True)),
        "bf16": bool(t_cfg.get("bf16", False)),
        "optim": t_cfg.get("optim", "paged_adamw_8bit"),
        "use_vllm": use_vllm,
        "vllm_mode": t_cfg.get("vllm_mode", "colocate"),
        "logging_steps": int(t_cfg.get("logging_steps", 1)),
        "save_steps": int(t_cfg.get("save_steps", cfg.checkpointing.save_steps)),
        "save_total_limit": cfg.checkpointing.keep_local_checkpoints,
        "seed": cfg.seed,
        "report_to": "wandb" if cfg.wandb.enabled else "none",
        "run_name": cfg.run_id,
    }
    grpo_raw_kwargs = {k: v for k, v in grpo_raw_kwargs.items() if v is not None}
    grpo_kwargs = filter_supported_kwargs(GRPOConfig, grpo_raw_kwargs)

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_funcs,
        train_dataset=train_ds,
        args=GRPOConfig(**grpo_kwargs),
        callbacks=[
            build_hf_sync_callback(cfg, sync_mgr),
            build_live_exec_eval_callback(cfg, val_records, bundle_dir, tokenizer),
        ],
    )

    console.print(
        f"[bold green]Starting GRPO ({cfg.run_id} | loss={t_cfg.get('loss_type')} | "
        f"reward={cfg.reward.mode} | beta={t_cfg.get('beta')}) on {len(train_ds)} prompts...[/bold green]"
    )
    try:
        trainer.train(resume_from_checkpoint=resume_ckpt)
    finally:
        reward_engine.close()

    final_dir = out_dir / "final_adapter"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    sync_mgr.push_checkpoint(final_dir, trainer.state.global_step, reason="final_adapter")
    return final_dir
