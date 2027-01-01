"""Tests for hierarchical anti-reward-hacking SQL rewards (sparse vs shaped modes)."""

from __future__ import annotations

from pathlib import Path

from verisql.config import RewardConfig, SandboxConfig
from verisql.data.build_bundle import build_synthetic_smoke_bundle
from verisql.verifier.rewards import VeriSQLRewardEngine


def _make_completion(sql: str, think: str = "Join employees and departments, then aggregate.") -> str:
    return f"<think>\n{think}\n</think>\n<sql>\n{sql}\n</sql>"


def test_anti_reward_hacking_blocks_select_1(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    build_synthetic_smoke_bundle(bundle_dir)

    import json

    row = json.loads((bundle_dir / "master_train.jsonl").read_text(encoding="utf-8").splitlines()[0])

    engine = VeriSQLRewardEngine(
        reward_cfg=RewardConfig(mode="shaped"),
        sandbox_cfg=SandboxConfig(max_workers=1),
        db_root=bundle_dir,
        log_to_wandb=False,
    )
    try:
        completions = [
            "Here is my SQL: SELECT 1;",  # Bad format
            _make_completion("SELECT 1"),  # Valid format & SQL, but ungrounded SELECT 1 hack
            _make_completion("SELECT bad_col FROM departments"),  # Grounded table, SQLite error
            _make_completion("SELECT dept_name, budget FROM departments"),  # Executes, matches arity (2 cols)
            _make_completion(row["gold_sql"]),  # Exact match
        ]
        scores = engine.score_batch(
            completions=completions,
            db_rel_paths=[row["db_rel_path"]] * len(completions),
            allowed_tables_list=[row["allowed_tables"]] * len(completions),
            gold_signatures=[row["gold_signature"]] * len(completions),
        )
    finally:
        engine.close()

    bad_fmt, select_one, exec_err, near_miss, exact = scores

    # Strict format failure gets negative penalty and skips execution
    assert not bad_fmt.strict_format_ok and bad_fmt.total == -0.50

    # SELECT 1 hack gets zero execution, signature, match, or efficiency reward
    assert select_one.strict_format_ok
    assert not select_one.schema_grounded
    assert not select_one.exec_ok
    assert select_one.r_exec == 0.0
    assert select_one.r_sig == 0.0
    assert select_one.r_match == 0.0
    assert select_one.r_eff == 0.0

    # Grounded query with runtime error gets negative exec penalty
    assert exec_err.schema_grounded and not exec_err.exec_ok and exec_err.r_exec < 0

    # Smooth monotonic shaping: bad_fmt < select_one < near_miss < exact
    assert bad_fmt.total < select_one.total < near_miss.total < exact.total
    assert near_miss.exec_ok and not near_miss.exact_match and near_miss.r_sig > 0 and near_miss.r_eff == 0.0
    assert exact.exact_match and exact.r_match > 1.0 and exact.r_eff > 0.0


def test_sparse_mode_only_rewards_format_and_exact_match(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    build_synthetic_smoke_bundle(bundle_dir)

    import json

    row = json.loads((bundle_dir / "master_train.jsonl").read_text(encoding="utf-8").splitlines()[0])

    engine = VeriSQLRewardEngine(
        reward_cfg=RewardConfig(mode="sparse"),
        sandbox_cfg=SandboxConfig(max_workers=1),
        db_root=bundle_dir,
        log_to_wandb=False,
    )
    try:
        scores = engine.score_batch(
            completions=[
                _make_completion("SELECT dept_name, budget FROM departments"),
                _make_completion(row["gold_sql"]),
            ],
            db_rel_paths=[row["db_rel_path"]] * 2,
            allowed_tables_list=[row["allowed_tables"]] * 2,
            gold_signatures=[row["gold_signature"]] * 2,
        )
    finally:
        engine.close()

    near_miss, exact = scores
    assert near_miss.r_ast == 0.0 and near_miss.r_exec == 0.0 and near_miss.r_sig == 0.0
    assert exact.exact_match and exact.total > near_miss.total + 1.0


def test_nogate_ablation_allows_select_1_reward_hacking(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    build_synthetic_smoke_bundle(bundle_dir)
    import json

    row = json.loads((bundle_dir / "master_train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    gated = VeriSQLRewardEngine(
        reward_cfg=RewardConfig(mode="shaped", require_schema_grounding=True),
        sandbox_cfg=SandboxConfig(max_workers=1),
        db_root=bundle_dir,
    )
    ungated = VeriSQLRewardEngine(
        reward_cfg=RewardConfig(mode="shaped", require_schema_grounding=False),
        sandbox_cfg=SandboxConfig(max_workers=1),
        db_root=bundle_dir,
    )
    try:
        hack = [_make_completion("SELECT 1, 2")]
        s_gated = gated.score_batch(hack, [row["db_rel_path"]], [row["allowed_tables"]], [row["gold_signature"]])[0]
        s_ungated = ungated.score_batch(hack, [row["db_rel_path"]], [row["allowed_tables"]], [row["gold_signature"]])[0]
    finally:
        gated.close()
        ungated.close()

    assert s_gated.r_exec == 0.0 and s_gated.r_sig == 0.0
    assert s_ungated.r_exec > 0.0 and s_ungated.r_sig > 0.0 and s_ungated.total > s_gated.total + 0.3
