"""Fault-tolerant 2-hour Hugging Face Hub checkpoint sync, 11h35m graceful stop, and live EX@1 eval."""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console

from verisql.config import RunConfig
from verisql.prompts import parse_completion
from verisql.verifier.sandbox import GoldSignature, SQLiteSandboxPool, match_against_gold

console = Console()
_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


def find_latest_local_checkpoint(output_dir: str | Path) -> tuple[Path | None, int]:
    """Find the highest-step local checkpoint-* directory inside output_dir."""
    root = Path(output_dir)
    if not root.exists():
        return None, 0
    best_path: Path | None = None
    best_step = 0
    for child in root.iterdir():
        if child.is_dir():
            m = _CKPT_RE.match(child.name)
            if m:
                step = int(m.group(1))
                if step > best_step:
                    best_step = step
                    best_path = child
    return best_path, best_step


class HFCheckpointSyncManager:
    """Handles pushing and auto-resuming resumable Trainer checkpoints on Hugging Face Hub."""

    def __init__(
        self,
        repo_id: str,
        run_id: str,
        token: str | None = None,
        api: Any | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.run_id = run_id
        self.token = token if token is not None else os.environ.get("HF_TOKEN", "")
        self._api = api

    def _get_api(self) -> Any:
        if self._api is None:
            from huggingface_hub import HfApi

            self._api = HfApi(token=self.token or None)
        return self._api

    @property
    def enabled(self) -> bool:
        return bool(self.repo_id and (self.token or self._api is not None))

    def ensure_repo(self) -> None:
        if not self.enabled:
            return
        api = self._get_api()
        api.create_repo(repo_id=self.repo_id, repo_type="model", exist_ok=True, private=True)

    def fetch_remote_manifest(self) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        api = self._get_api()
        manifest_path = f"{self.run_id}/latest.json"
        try:
            local_file = api.hf_hub_download(
                repo_id=self.repo_id,
                filename=manifest_path,
                repo_type="model",
                token=self.token or None,
            )
            return json.loads(Path(local_file).read_text(encoding="utf-8"))
        except Exception:
            return None

    def resolve_resume_checkpoint(self, local_output_dir: str | Path) -> str | None:
        """Compare local vs remote HF checkpoints and download remote if newer."""
        out_dir = Path(local_output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        local_path, local_step = find_latest_local_checkpoint(out_dir)

        remote_manifest = self.fetch_remote_manifest()
        remote_step = int(remote_manifest.get("step", 0)) if remote_manifest else 0

        if remote_manifest and remote_step > local_step:
            ckpt_name = str(remote_manifest["checkpoint_name"])
            remote_prefix = f"{self.run_id}/{ckpt_name}"
            console.print(
                f"[cyan]Resuming {self.run_id}: pulling newer HF checkpoint {remote_prefix} "
                f"(remote step {remote_step} > local step {local_step})...[/cyan]"
            )
            api = self._get_api()
            api.snapshot_download(
                repo_id=self.repo_id,
                repo_type="model",
                allow_patterns=[f"{remote_prefix}/**"],
                local_dir=str(out_dir / "_hf_pull"),
                token=self.token or None,
            )
            pulled_dir = out_dir / "_hf_pull" / self.run_id / ckpt_name
            target_dir = out_dir / ckpt_name
            if pulled_dir.exists():
                if target_dir.exists():
                    import shutil

                    shutil.rmtree(target_dir)
                pulled_dir.rename(target_dir)
                return str(target_dir)

        if local_path is not None:
            console.print(f"[cyan]Resuming {self.run_id} from local {local_path} (step {local_step})[/cyan]")
            return str(local_path)

        return None

    def push_checkpoint(self, ckpt_dir: str | Path, step: int, reason: str = "scheduled") -> bool:
        """Upload a full Trainer checkpoint directory and atomically update latest.json."""
        if not self.enabled:
            return False
        ckpt_path = Path(ckpt_dir)
        if not ckpt_path.exists():
            return False

        self.ensure_repo()
        api = self._get_api()
        ckpt_name = ckpt_path.name
        path_in_repo = f"{self.run_id}/{ckpt_name}"

        console.print(
            f"[green]Syncing {self.run_id} step {step} ({reason}) -> hf://{self.repo_id}/{path_in_repo}[/green]"
        )
        api.upload_folder(
            folder_path=str(ckpt_path),
            repo_id=self.repo_id,
            path_in_repo=path_in_repo,
            repo_type="model",
            commit_message=f"[{self.run_id}] checkpoint step {step} ({reason})",
        )

        manifest = {
            "run_id": self.run_id,
            "step": int(step),
            "checkpoint_name": ckpt_name,
            "reason": reason,
            "pushed_at": datetime.now(timezone.utc).isoformat(),
        }
        manifest_local = ckpt_path.parent / "_latest_manifest.json"
        manifest_local.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        api.upload_file(
            path_or_fileobj=str(manifest_local),
            path_in_repo=f"{self.run_id}/latest.json",
            repo_id=self.repo_id,
            repo_type="model",
            commit_message=f"[{self.run_id}] update latest.json -> step {step}",
        )
        return True


def build_hf_sync_callback(cfg: RunConfig, sync_manager: HFCheckpointSyncManager) -> Any:
    """Create a Transformers TrainerCallback enforcing 2-hour HF sync and 11h35m Kaggle cutoff guard."""
    from transformers import TrainerCallback

    class HFCheckpointSyncCallback(TrainerCallback):
        def __init__(self) -> None:
            self.session_start = time.monotonic()
            self.last_push_time = self.session_start
            self.sync_interval_s = cfg.checkpointing.sync_interval_minutes * 60.0
            self.max_session_s = cfg.checkpointing.max_session_minutes * 60.0
            self._pending_reason = "interval"

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            del args, kwargs
            now = time.monotonic()
            if (now - self.session_start) >= self.max_session_s:
                console.print(
                    f"[yellow]Session limit ({cfg.checkpointing.max_session_minutes}m) reached at step "
                    f"{state.global_step}. Saving & pushing final checkpoint before Kaggle 12h cutoff.[/yellow]"
                )
                self._pending_reason = "kaggle_cutoff_guard"
                control.should_save = True
                control.should_training_stop = True
            elif (now - self.last_push_time) >= self.sync_interval_s:
                self._pending_reason = "2h_timer"
                control.should_save = True
            return control

        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            del kwargs
            ckpt_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            now = time.monotonic()
            should_push = (
                self._pending_reason in ("2h_timer", "kaggle_cutoff_guard")
                or (now - self.last_push_time) >= self.sync_interval_s
                or control.should_training_stop
            )
            if should_push and ckpt_dir.exists():
                try:
                    if sync_manager.push_checkpoint(ckpt_dir, state.global_step, reason=self._pending_reason):
                        self.last_push_time = time.monotonic()
                except Exception as exc:
                    console.print(f"[red]HF checkpoint push failed (non-fatal): {exc}[/red]")
                finally:
                    self._pending_reason = "interval"
            return control

    return HFCheckpointSyncCallback()


def build_live_exec_eval_callback(
    cfg: RunConfig,
    val_records: list[dict[str, Any]],
    db_root: Path,
    tokenizer: Any,
) -> Any:
    """Periodic greedy EX@1 validation callback so SFT, DPO, and GRPO log identical W&B curves."""
    from transformers import TrainerCallback

    class LiveExecEvalCallback(TrainerCallback):
        def __init__(self) -> None:
            self.every = max(int(cfg.wandb.log_eval_every_steps), 1)
            self.subset = val_records[: min(len(val_records), 48)]  # Fast ~45s greedy slice on T4
            self.pool = SQLiteSandboxPool(cfg.sandbox)

        def on_step_end(self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any) -> Any:
            del args, kwargs
            if not self.subset or model is None or state.global_step <= 0:
                return control
            if state.global_step % self.every != 0:
                return control

            self._run_eval(model, state.global_step)
            return control

        def _run_eval(self, model: Any, step: int) -> None:
            import torch

            was_training = model.training
            used_unsloth_switch = False
            try:
                from unsloth import FastLanguageModel

                FastLanguageModel.for_inference(model)
                used_unsloth_switch = True
            except Exception:
                model.eval()

            completions: list[str] = []
            try:
                with torch.inference_mode():
                    for row in self.subset:
                        prompt_text = tokenizer.apply_chat_template(
                            row["prompt"], tokenize=False, add_generation_prompt=True
                        )
                        inputs = tokenizer(
                            prompt_text,
                            return_tensors="pt",
                            truncation=True,
                            max_length=1536,
                        ).to(model.device)
                        out_ids = model.generate(
                            **inputs,
                            max_new_tokens=384,
                            do_sample=False,
                            use_cache=True,
                            pad_token_id=tokenizer.eos_token_id,
                        )
                        gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
                        completions.append(tokenizer.decode(gen_ids, skip_special_tokens=True))
            finally:
                if used_unsloth_switch:
                    try:
                        from unsloth import FastLanguageModel

                        FastLanguageModel.for_training(model)
                    except Exception:
                        pass
                if was_training:
                    model.train()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            parsed = [parse_completion(c) for c in completions]
            tasks = [(db_root / row["db_rel_path"], p.sql) for row, p in zip(self.subset, parsed, strict=True)]
            exec_results = self.pool.execute_batch(tasks)

            n = len(self.subset)
            fmt_ok = sum(p.strict_format_ok for p in parsed) / n
            exec_ok = sum(r.ok for r in exec_results) / n
            exact = 0
            for row, res in zip(self.subset, exec_results, strict=True):
                gold = GoldSignature.from_dict(row["gold_signature"])
                is_match, _ = match_against_gold(res, gold, float_tol=cfg.sandbox.float_tol)
                exact += int(is_match)
            ex_at_1 = exact / n

            console.print(
                f"[bold magenta][{cfg.run_id} step {step} live-val][/bold magenta] "
                f"EX@1={ex_at_1:.3f} | ExecOK={exec_ok:.3f} | FormatOK={fmt_ok:.3f}"
            )
            eval_record = {
                "run_id": cfg.run_id,
                "step": step,
                "ex_at_1": round(ex_at_1, 4),
                "exec_ok_rate": round(exec_ok, 4),
                "format_rate": round(fmt_ok, 4),
                "n": n,
            }
            history_path = cfg.run_output_dir / "eval_history.jsonl"
            history_path.parent.mkdir(parents=True, exist_ok=True)
            with history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(eval_record) + "\n")
            try:
                import wandb

                if wandb.run is not None:
                    wandb.log(
                        {
                            "eval/ex_at_1": ex_at_1,
                            "eval/exec_ok_rate": exec_ok,
                            "eval/format_rate": fmt_ok,
                            "eval/step": step,
                        },
                        step=step,
                    )
            except Exception:
                pass

    return LiveExecEvalCallback()
