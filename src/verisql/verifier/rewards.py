"""Hierarchical schema-grounded SQL reward engine with anti-reward-hacking gates."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from verisql.config import RewardConfig, RunConfig, SandboxConfig
from verisql.prompts import parse_completion
from verisql.verifier.sandbox import (
    GoldSignature,
    SQLiteSandboxPool,
    inspect_sql_ast,
    match_against_gold,
)


@dataclass(frozen=True)
class RewardBreakdown:
    total: float
    r_fmt: float
    r_ast: float
    r_exec: float
    r_sig: float
    r_match: float
    r_eff: float
    strict_format_ok: bool
    schema_grounded: bool
    exec_ok: bool
    exact_match: bool
    timed_out: bool
    think_chars: int


def _extract_completion_text(completion: Any) -> str:
    """Handle both raw strings and TRL chat-formatted completion lists."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        first = completion[0]
        if isinstance(first, dict) and "content" in first:
            return str(first["content"])
    if isinstance(completion, dict) and "content" in completion:
        return str(completion["content"])
    return str(completion)


class VeriSQLRewardEngine:
    """Computes sparse or multi-stage shaped execution rewards for GRPO rollouts."""

    def __init__(
        self,
        reward_cfg: RewardConfig,
        sandbox_cfg: SandboxConfig,
        db_root: str | Path,
        log_to_wandb: bool = False,
    ) -> None:
        self.reward_cfg = reward_cfg
        self.sandbox_cfg = sandbox_cfg
        self.db_root = Path(db_root)
        self.log_to_wandb = log_to_wandb
        self.pool = SQLiteSandboxPool(sandbox_cfg)
        self._step_counter = 0

    def close(self) -> None:
        self.pool.close()

    def score_batch(
        self,
        completions: list[Any],
        db_rel_paths: list[str],
        allowed_tables_list: list[list[str]],
        gold_signatures: list[GoldSignature | dict[str, Any]],
    ) -> list[RewardBreakdown]:
        w = self.reward_cfg.weights
        parsed_list = [parse_completion(_extract_completion_text(c)) for c in completions]
        ast_list = [
            inspect_sql_ast(p.sql, allowed_tables=tables) if p.sql else inspect_sql_ast("", allowed_tables=tables)
            for p, tables in zip(parsed_list, allowed_tables_list, strict=True)
        ]

        # Execute queries that pass strict format AND valid read-only AST (+ schema grounding unless disabled)
        exec_indices: list[int] = []
        exec_tasks: list[tuple[Path, str]] = []
        for idx, (parsed, ast_info, rel_db) in enumerate(zip(parsed_list, ast_list, db_rel_paths, strict=True)):
            should_exec = (
                parsed.strict_format_ok
                and ast_info.is_valid_sql
                and ast_info.is_read_only
                and (
                    ast_info.schema_grounded
                    or self.reward_cfg.mode == "sparse"
                    or not self.reward_cfg.require_schema_grounding
                )
            )
            if should_exec:
                db_path = Path(rel_db)
                if not db_path.is_absolute():
                    db_path = self.db_root / rel_db
                exec_indices.append(idx)
                exec_tasks.append((db_path, parsed.sql))

        exec_outputs = self.pool.execute_batch(exec_tasks) if exec_tasks else []
        exec_by_idx = dict(zip(exec_indices, exec_outputs, strict=True))

        breakdowns: list[RewardBreakdown] = []
        for idx, (parsed, ast_info, raw_gold) in enumerate(zip(parsed_list, ast_list, gold_signatures, strict=True)):
            gold = raw_gold if isinstance(raw_gold, GoldSignature) else GoldSignature.from_dict(raw_gold)
            think_chars = len(parsed.think_text)

            # Gate 1: Strict <think>...</think>\n<sql>...</sql> contract
            if not parsed.strict_format_ok:
                breakdowns.append(
                    RewardBreakdown(
                        total=w.format_fail,
                        r_fmt=w.format_fail,
                        r_ast=0.0,
                        r_exec=0.0,
                        r_sig=0.0,
                        r_match=0.0,
                        r_eff=0.0,
                        strict_format_ok=False,
                        schema_grounded=ast_info.schema_grounded,
                        exec_ok=False,
                        exact_match=False,
                        timed_out=False,
                        think_chars=think_chars,
                    )
                )
                continue

            r_fmt = w.format_pass
            exec_res = exec_by_idx.get(idx)

            # Sparse mode (Run 3: DeepSeek-R1-Zero binary outcome baseline)
            if self.reward_cfg.mode == "sparse":
                exact = False
                exec_ok = bool(exec_res and exec_res.ok)
                timed_out = bool(exec_res and exec_res.timed_out)
                if exec_ok and exec_res is not None:
                    exact, _ = match_against_gold(exec_res, gold, float_tol=self.sandbox_cfg.float_tol)
                r_match = w.exact_match if exact else 0.0
                total = r_fmt + r_match
                breakdowns.append(
                    RewardBreakdown(
                        total=total,
                        r_fmt=r_fmt,
                        r_ast=0.0,
                        r_exec=0.0,
                        r_sig=0.0,
                        r_match=r_match,
                        r_eff=0.0,
                        strict_format_ok=True,
                        schema_grounded=ast_info.schema_grounded,
                        exec_ok=exec_ok,
                        exact_match=exact,
                        timed_out=timed_out,
                        think_chars=think_chars,
                    )
                )
                continue

            # Shaped mode (Runs 4 & 5): Hierarchical schema-grounded SQL reward
            r_ast = 0.0
            if ast_info.is_valid_sql and ast_info.is_read_only:
                r_ast += w.ast_valid
                if ast_info.all_tables_exist:
                    r_ast += w.schema_grounded

            # Anti-reward-hacking gate: queries like `SELECT 1;` have schema_grounded == False
            gate_ok = ast_info.is_valid_sql and ast_info.is_read_only and (
                ast_info.schema_grounded or not self.reward_cfg.require_schema_grounding
            )
            if not gate_ok:
                total = r_fmt + r_ast
                breakdowns.append(
                    RewardBreakdown(
                        total=total,
                        r_fmt=r_fmt,
                        r_ast=r_ast,
                        r_exec=0.0,
                        r_sig=0.0,
                        r_match=0.0,
                        r_eff=0.0,
                        strict_format_ok=True,
                        schema_grounded=ast_info.schema_grounded,
                        exec_ok=False,
                        exact_match=False,
                        timed_out=False,
                        think_chars=think_chars,
                    )
                )
                continue

            if exec_res is None or not exec_res.ok:
                r_exec = w.exec_fail
                total = r_fmt + r_ast + r_exec
                breakdowns.append(
                    RewardBreakdown(
                        total=total,
                        r_fmt=r_fmt,
                        r_ast=r_ast,
                        r_exec=r_exec,
                        r_sig=0.0,
                        r_match=0.0,
                        r_eff=0.0,
                        strict_format_ok=True,
                        schema_grounded=ast_info.schema_grounded,
                        exec_ok=False,
                        exact_match=False,
                        timed_out=bool(exec_res and exec_res.timed_out),
                        think_chars=think_chars,
                    )
                )
                continue

            # Live SQLite execution succeeded cleanly
            r_exec = w.exec_ok
            exact, token_jaccard = match_against_gold(
                exec_res, gold, float_tol=self.sandbox_cfg.float_tol
            )

            # Result signature bridge reward (smooth gradient on complex multi-join near-misses)
            r_sig = 0.0
            if exec_res.col_count == gold.col_count:
                r_sig += w.sig_col_arity
            if (exec_res.row_count > 0) == (gold.row_count > 0):
                r_sig += w.sig_non_empty
            r_sig += w.sig_row_sim * token_jaccard

            r_match = w.exact_match if exact else 0.0

            # Conditional efficiency bonus (strictly gated on exact_match == True)
            r_eff = 0.0
            if exact:
                eff_parts = 0.0
                # 1. Avoid spurious SELECT * unless gold also used SELECT *
                if not ast_info.uses_select_star or gold.gold_uses_star:
                    eff_parts += 0.40
                # 2. Query plan / VM step efficiency relative to gold query
                if gold.gold_vm_steps <= 0 or exec_res.vm_steps <= max(gold.gold_vm_steps * 1.5, 50_000):
                    eff_parts += 0.35
                # 3. Concise reasoning without padding explosion (<1800 chars ≈ 450 tokens)
                if 40 <= think_chars <= 1800:
                    eff_parts += 0.25
                r_eff = w.efficiency_max * eff_parts

            total = r_fmt + r_ast + r_exec + r_sig + r_match + r_eff
            breakdowns.append(
                RewardBreakdown(
                    total=total,
                    r_fmt=r_fmt,
                    r_ast=r_ast,
                    r_exec=r_exec,
                    r_sig=r_sig,
                    r_match=r_match,
                    r_eff=r_eff,
                    strict_format_ok=True,
                    schema_grounded=ast_info.schema_grounded,
                    exec_ok=True,
                    exact_match=exact,
                    timed_out=False,
                    think_chars=think_chars,
                )
            )

        self._maybe_log_metrics(breakdowns)
        return breakdowns

    def _maybe_log_metrics(self, breakdowns: list[RewardBreakdown]) -> None:
        if not breakdowns:
            return
        self._step_counter += 1
        n = len(breakdowns)
        if self._step_counter % 25 == 0:
            print(
                f"[verisql_telemetry batch={self._step_counter}] "
                f"fmt={sum(b.strict_format_ok for b in breakdowns)/n:.3f} "
                f"grounded={sum(b.schema_grounded for b in breakdowns)/n:.3f} "
                f"exec_ok={sum(b.exec_ok for b in breakdowns)/n:.3f} "
                f"exact={sum(b.exact_match for b in breakdowns)/n:.3f} "
                f"reward={sum(b.total for b in breakdowns)/n:.3f}",
                flush=True,
            )
        if not self.log_to_wandb:
            return
        try:
            import wandb

            if wandb.run is None:
                return
            wandb.log(
                {
                    "verisql_reward/total": sum(b.total for b in breakdowns) / n,
                    "verisql_reward/r_fmt": sum(b.r_fmt for b in breakdowns) / n,
                    "verisql_reward/r_ast": sum(b.r_ast for b in breakdowns) / n,
                    "verisql_reward/r_exec": sum(b.r_exec for b in breakdowns) / n,
                    "verisql_reward/r_sig": sum(b.r_sig for b in breakdowns) / n,
                    "verisql_reward/r_match": sum(b.r_match for b in breakdowns) / n,
                    "verisql_reward/r_eff": sum(b.r_eff for b in breakdowns) / n,
                    "verisql_rates/format_ok": sum(b.strict_format_ok for b in breakdowns) / n,
                    "verisql_rates/schema_grounded": sum(b.schema_grounded for b in breakdowns) / n,
                    "verisql_rates/exec_ok": sum(b.exec_ok for b in breakdowns) / n,
                    "verisql_rates/exact_match": sum(b.exact_match for b in breakdowns) / n,
                    "verisql_rates/timeout": sum(b.timed_out for b in breakdowns) / n,
                    "verisql_rates/avg_think_chars": sum(b.think_chars for b in breakdowns) / n,
                },
                commit=False,
            )
        except Exception:
            pass


def make_trl_reward_funcs(
    cfg: RunConfig,
    db_root: str | Path,
) -> tuple[list[Callable[..., list[float]]], VeriSQLRewardEngine]:
    """Build the TRL GRPOTrainer-compatible reward function list and return the engine handle."""
    engine = VeriSQLRewardEngine(
        reward_cfg=cfg.reward,
        sandbox_cfg=cfg.sandbox,
        db_root=db_root,
        log_to_wandb=cfg.wandb.enabled,
    )

    def verisql_execution_reward(
        completions: list[Any],
        db_rel_path: list[str],
        allowed_tables: list[list[str]],
        gold_signature: list[dict[str, Any]],
        **kwargs: Any,
    ) -> list[float]:
        del kwargs
        results = engine.score_batch(
            completions=completions,
            db_rel_paths=db_rel_path,
            allowed_tables_list=allowed_tables,
            gold_signatures=gold_signature,
        )
        return [r.total for r in results]

    verisql_execution_reward.__name__ = f"verisql_{cfg.reward.mode}_reward"
    return [verisql_execution_reward], engine
