"""Deterministic SQLite execution sandbox and hierarchical GRPO reward functions."""

from verisql.verifier.rewards import RewardBreakdown, VeriSQLRewardEngine, make_trl_reward_funcs
from verisql.verifier.sandbox import (
    ASTInspection,
    ExecutionResult,
    GoldSignature,
    SQLiteSandboxPool,
    build_gold_signature,
    execute_sql_safe,
    inspect_sql_ast,
    match_against_gold,
)

__all__ = [
    "ASTInspection",
    "ExecutionResult",
    "GoldSignature",
    "RewardBreakdown",
    "SQLiteSandboxPool",
    "VeriSQLRewardEngine",
    "build_gold_signature",
    "execute_sql_safe",
    "inspect_sql_ast",
    "make_trl_reward_funcs",
    "match_against_gold",
]
