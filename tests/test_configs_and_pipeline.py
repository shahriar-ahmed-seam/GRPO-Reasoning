"""Tests for YAML ablation configs, prompt parsing, and end-to-end synthetic pipeline."""

from __future__ import annotations

from pathlib import Path

from verisql.config import load_run_config
from verisql.data.build_bundle import build_bundle
from verisql.data.curate_splits import curate_offline_splits
from verisql.eval.benchmark import evaluate_split, render_leaderboard
from verisql.prompts import parse_completion

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_all_five_ablation_configs_load_and_differ_as_planned() -> None:
    c1 = load_run_config(REPO_ROOT / "configs/run_1_sft.yaml")
    c2 = load_run_config(REPO_ROOT / "configs/run_2_dpo.yaml")
    c3 = load_run_config(REPO_ROOT / "configs/run_3_grpo_sparse.yaml")
    c4 = load_run_config(REPO_ROOT / "configs/run_4_drgrpo_shaped.yaml")
    c5 = load_run_config(REPO_ROOT / "configs/run_5_dapo_highkl.yaml")

    assert c1.method == "sft"
    assert c2.method == "dpo" and c2.training["beta"] == 0.1
    assert c3.method == "grpo" and c3.reward.mode == "sparse" and c3.training["loss_type"] == "grpo"
    assert (
        c4.method == "grpo"
        and c4.reward.mode == "shaped"
        and c4.training["loss_type"] == "dr_grpo"
        and c4.training["beta"] == 0.001
        and c4.training["scale_rewards"] is False
    )
    assert (
        c5.method == "grpo"
        and c5.reward.mode == "shaped"
        and c5.training["loss_type"] == "dapo"
        and c5.training["beta"] == 0.04
        and c5.training["epsilon_high"] == 0.28
    )
    for cfg in (c3, c4, c5):
        gen_bs = cfg.training["per_device_train_batch_size"] * cfg.training["gradient_accumulation_steps"]
        assert gen_bs % cfg.training["num_generations"] == 0
        assert cfg.training["top_k"] > 0

    # Verify single-factor factorial de-confounding controls at fixed beta = 0.001
    c3b = load_run_config(REPO_ROOT / "configs/run_3b_grpo_shaped.yaml")
    c4b = load_run_config(REPO_ROOT / "configs/run_4b_drgrpo_sparse.yaml")
    c5b = load_run_config(REPO_ROOT / "configs/run_5b_dapo_lowkl.yaml")
    assert c3b.training["beta"] == c4.training["beta"] == 0.001 and c3b.reward.mode == "shaped" and c3b.training["loss_type"] == "grpo"
    assert c4b.training["beta"] == c4.training["beta"] == 0.001 and c4b.reward.mode == "sparse" and c4b.training["loss_type"] == "dr_grpo"
    assert c5b.training["beta"] == c4.training["beta"] == 0.001 and c5b.reward.mode == "shaped" and c5b.training["loss_type"] == "dapo"
    assert load_run_config(REPO_ROOT / "configs/run_4_drgrpo_shaped_s101.yaml").seed == 101
    assert load_run_config(REPO_ROOT / "configs/run_4_drgrpo_shaped_s202.yaml").seed == 202


def test_prompt_parser_strict_vs_loose() -> None:
    good = parse_completion("<think>Join tables.</think>\n<sql>SELECT name FROM employees</sql>")
    assert good.strict_format_ok
    assert good.extraction_mode == "strict_xml"
    assert good.sql == "SELECT name FROM employees"

    fenced = parse_completion("Sure! ```sql\nSELECT name FROM employees\n```")
    assert not fenced.strict_format_ok
    assert fenced.extraction_mode == "markdown_fence"
    assert fenced.sql == "SELECT name FROM employees"

    # Untuned baseline writing <think>...</think> followed by bare SELECT without <sql> tags
    lenient = parse_completion("<think>We only need employee names.</think>\nSELECT name FROM employees;")
    assert not lenient.strict_format_ok
    assert lenient.extraction_mode == "lenient_regex"
    assert lenient.sql == "SELECT name FROM employees"

    # Truncated <sql> tag at max_tokens limit
    unclosed = parse_completion("<think>Long trace...</think>\n<sql>\nSELECT COUNT(*) FROM employees")
    assert not unclosed.strict_format_ok
    assert unclosed.extraction_mode == "unclosed_xml"
    assert unclosed.sql == "SELECT COUNT(*) FROM employees"


def test_end_to_end_synthetic_prep_curate_and_gold_eval(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "smoke_bundle"
    manifest = build_bundle(output_dir=bundle_dir, synthetic_smoke=True)
    assert manifest["num_databases"] == 1

    splits = curate_offline_splits(bundle_dir)
    assert splits["sft_train"] > 0
    assert splits["grpo_train"] > 0
    assert splits["dpo_train"] > 0

    report_path = tmp_path / "gold_eval.json"
    report = evaluate_split(
        split_path=bundle_dir / "eval_spider_dev.jsonl",
        bundle_dir=bundle_dir,
        backend="gold",
        model_name="gold-reference",
        label="Gold-Reference",
        output_path=report_path,
    )
    assert report["metrics"]["ex_at_1"] == 1.0
    assert report["metrics"]["valid_sql_rate"] == 1.0
    assert report["metrics"]["strict_format_rate"] == 1.0

    md = render_leaderboard([report_path])
    assert "Gold-Reference" in md and "100.0%" in md
