"""Typed YAML configuration loader with base-config merging and env interpolation."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _interpolate_env(obj: Any) -> Any:
    if isinstance(obj, str):
        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default_val = match.group(2) if match.group(2) is not None else ""
            return os.environ.get(var_name, default_val)

        return _ENV_PATTERN.sub(_replace, obj)
    if isinstance(obj, dict):
        return {k: _interpolate_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_interpolate_env(v) for v in obj]
    return obj


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


class ModelConfig(BaseModel):
    base_model: str = "unsloth/Qwen2.5-Coder-3B-Instruct-bnb-4bit"
    eval_base_model: str = "Qwen/Qwen2.5-Coder-3B-Instruct"
    max_seq_length: int = 2048
    load_in_4bit: bool = True
    fast_inference: bool = True
    gpu_memory_utilization: float = 0.52
    lora_rank: int = 32
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


class DataConfig(BaseModel):
    bundle_dir: str = "/kaggle/input/verisql-sqlite-bundle"
    local_bundle_dir: str = "data/bundle"
    max_db_size_mb: int = 150
    sample_rows_per_table: int = 2
    max_cell_chars: int = 48
    val_eval_size: int = 150

    def resolve_bundle_dir(self) -> Path:
        kaggle_path = Path(self.bundle_dir)
        if (kaggle_path / "master_train.jsonl").exists():
            return kaggle_path
        kaggle_root = Path("/kaggle/input")
        if kaggle_root.exists():
            for match in kaggle_root.rglob("master_train.jsonl"):
                return match.parent
        return Path(self.local_bundle_dir)


class SandboxConfig(BaseModel):
    max_vm_steps: int = 2_000_000
    timeout_seconds: float = 1.5
    progress_handler_interval: int = 10_000
    max_workers: int = 4
    float_tol: float = 1e-4


class CheckpointingConfig(BaseModel):
    output_root: str = "outputs"
    sync_interval_minutes: float = 110.0
    save_steps: int = 100
    max_session_minutes: float = 695.0
    hf_checkpoint_repo: str = "verisql-3b-checkpoints"
    keep_local_checkpoints: int = 2


class WandbConfig(BaseModel):
    enabled: bool = True
    project: str = "verisql-3b-grpo"
    entity: str = ""
    log_eval_every_steps: int = 100


class RewardWeights(BaseModel):
    format_pass: float = 0.15
    format_fail: float = -0.50
    ast_valid: float = 0.10
    schema_grounded: float = 0.10
    exec_ok: float = 0.20
    exec_fail: float = -0.10
    sig_col_arity: float = 0.10
    sig_non_empty: float = 0.05
    sig_row_sim: float = 0.10
    exact_match: float = 1.25
    efficiency_max: float = 0.15


class RewardConfig(BaseModel):
    mode: Literal["sparse", "shaped"] = "shaped"
    require_schema_grounding: bool = True
    weights: RewardWeights = Field(default_factory=RewardWeights)


class RunConfig(BaseModel):
    project_name: str = "verisql-3b-grpo"
    seed: int = 42
    run_id: str = "run_default"
    method: Literal["sft", "dpo", "grpo"] = "grpo"
    description: str = ""
    model: ModelConfig = Field(default_factory=ModelConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    checkpointing: CheckpointingConfig = Field(default_factory=CheckpointingConfig)
    wandb: WandbConfig = Field(default_factory=WandbConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)
    training: dict[str, Any] = Field(default_factory=dict)

    @property
    def run_output_dir(self) -> Path:
        return Path(self.checkpointing.output_root) / self.run_id


def load_run_config(config_path: str | Path, base_path: str | Path | None = None) -> RunConfig:
    """Load a run YAML and merge it onto base.yaml with environment interpolation."""
    cfg_path = Path(config_path).resolve()
    if base_path is None:
        candidate = cfg_path.parent / "base.yaml"
        base_data = yaml.safe_load(candidate.read_text(encoding="utf-8")) if candidate.exists() else {}
    else:
        base_data = yaml.safe_load(Path(base_path).read_text(encoding="utf-8"))

    run_data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    merged = _deep_merge(base_data or {}, run_data)
    interpolated = _interpolate_env(merged)
    return RunConfig.model_validate(interpolated)
