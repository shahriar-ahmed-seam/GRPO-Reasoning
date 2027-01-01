"""Unified Typer CLI entrypoint for VeriSQL-3B data prep, training, eval, GGUF export, and arena."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from verisql.config import load_run_config

app = typer.Typer(
    name="verisql",
    help="VeriSQL-3B: Execution-verified Text-to-SQL RL post-training (SFT / DPO / GRPO / Dr.GRPO / DAPO).",
    no_args_is_help=True,
)
console = Console()


@app.command("prep")
def cmd_prep(
    output_dir: Path = typer.Option(Path("data/bundle"), help="Destination for the pre-indexed SQLite bundle."),
    cache_dir: Path = typer.Option(Path("data/cache"), help="Download cache directory."),
    spider_db_dir: Path | None = typer.Option(None, help="Existing local Spider database directory."),
    bird_train_json: Path | None = typer.Option(None, help="Path to BIRD train.json."),
    bird_train_db_dir: Path | None = typer.Option(None, help="Path to BIRD train_databases/."),
    bird_minidev_json: Path | None = typer.Option(None, help="Path to BIRD mini_dev_sqlite.json."),
    bird_minidev_db_dir: Path | None = typer.Option(None, help="Path to BIRD dev_databases/."),
    include_bird_minidev: bool = typer.Option(False, help="Auto-download official BIRD Mini-Dev SQLite (~800 MB)."),
    max_db_size_mb: int = typer.Option(150, help="Skip SQLite DBs larger than this size in MB."),
    synthetic_smoke: bool = typer.Option(False, help="Build fast offline multi-table smoke bundle."),
    seed: int = typer.Option(42, help="Random seed."),
) -> None:
    """Build the SQLite bundle, precompute gold signatures, and curate offline splits."""
    from verisql.data.build_bundle import build_bundle
    from verisql.data.curate_splits import curate_offline_splits

    manifest = build_bundle(
        output_dir=output_dir,
        cache_dir=cache_dir,
        spider_db_dir=spider_db_dir,
        bird_train_json=bird_train_json,
        bird_train_db_dir=bird_train_db_dir,
        bird_minidev_json=bird_minidev_json,
        bird_minidev_db_dir=bird_minidev_db_dir,
        include_bird_minidev=include_bird_minidev,
        max_db_size_mb=max_db_size_mb,
        synthetic_smoke=synthetic_smoke,
        seed=seed,
    )
    split_summary = curate_offline_splits(bundle_dir=output_dir, seed=seed)
    console.print({"manifest": manifest, "splits": split_summary})


@app.command("curate")
def cmd_curate(
    bundle_dir: Path = typer.Option(Path("data/bundle"), help="Existing pre-indexed SQLite bundle directory."),
    min_grpo_complexity: int = typer.Option(2, help="Minimum sqlglot AST complexity for hard GRPO prompts."),
    max_grpo_prompts: int = typer.Option(3500, help="Maximum GRPO curriculum prompt count."),
    seed: int = typer.Option(42, help="Random seed."),
) -> None:
    """Re-curate SFT, bootstrap DPO, and GRPO splits from an existing master_train.jsonl."""
    from verisql.data.curate_splits import curate_offline_splits

    curate_offline_splits(
        bundle_dir=bundle_dir,
        min_grpo_complexity=min_grpo_complexity,
        max_grpo_prompts=max_grpo_prompts,
        seed=seed,
    )


@app.command("probe")
def cmd_probe(
    bundle_dir: Path = typer.Option(Path("data/bundle"), help="Path to pre-indexed SQLite bundle."),
    model_name: str = typer.Option("Qwen/Qwen2.5-Coder-3B-Instruct", help="Base model for pass@k probe."),
    num_samples: int = typer.Option(8, help="Rollouts per prompt (k)."),
    max_prompts: int = typer.Option(5000, help="Maximum train prompts to probe."),
) -> None:
    """Run GPU vLLM pass@k rollout probe to mine on-policy DPO pairs & Goldilocks GRPO curriculum."""
    from verisql.data.curate_splits import run_pass_at_k_probe

    run_pass_at_k_probe(
        bundle_dir=bundle_dir,
        model_name=model_name,
        num_samples=num_samples,
        max_prompts=max_prompts,
    )


@app.command("train")
def cmd_train(
    config: Path = typer.Option(..., "--config", "-c", help="Path to run YAML (e.g., configs/run_4_drgrpo_shaped.yaml)."),
    auto_resume: bool = typer.Option(True, help="Auto-resume from newest local or HF Hub checkpoint."),
    max_steps: int | None = typer.Option(None, help="Override max_steps (e.g. 5 for Kaggle smoke run)."),
) -> None:
    """Run an SFT, DPO, or GRPO/Dr.GRPO/DAPO worker from a declarative YAML config."""
    cfg = load_run_config(config)
    console.print(f"[bold cyan]Loaded {cfg.run_id}[/bold cyan] ({cfg.method}) — {cfg.description}")

    if cfg.method == "sft":
        from verisql.training.train_sft import run_sft

        run_sft(cfg, auto_resume=auto_resume, max_steps_override=max_steps)
    elif cfg.method == "dpo":
        from verisql.training.train_dpo import run_dpo

        run_dpo(cfg, auto_resume=auto_resume, max_steps_override=max_steps)
    elif cfg.method == "grpo":
        from verisql.training.train_grpo import run_grpo

        run_grpo(cfg, auto_resume=auto_resume, max_steps_override=max_steps)
    else:
        raise typer.BadParameter(f"Unknown method: {cfg.method}")


@app.command("eval")
def cmd_eval(
    split: Path = typer.Option(..., help="Path to eval JSONL (e.g., data/bundle/eval_spider_dev.jsonl)."),
    bundle_dir: Path = typer.Option(Path("data/bundle"), help="Bundle root containing databases/."),
    backend: str = typer.Option("vllm", help="Inference backend: vllm | ollama | openai | gold."),
    model: str = typer.Option("Qwen/Qwen2.5-Coder-3B-Instruct", help="Model ID or Ollama tag."),
    label: str | None = typer.Option(None, help="Display label for leaderboard."),
    adapter: str | None = typer.Option(None, help="Optional LoRA adapter directory (for vllm backend)."),
    k: int = typer.Option(1, help="Number of samples per prompt (EX@k / Maj@k)."),
    max_tokens: int = typer.Option(512, help="Max generated tokens per completion."),
    limit: int | None = typer.Option(None, help="Evaluate only the first N prompts."),
    quantization: str | None = typer.Option(None, help="Optional vLLM quantization (e.g. bitsandbytes)."),
    strip_evidence: bool = typer.Option(False, help="Omit BIRD external knowledge evidence hints from prompts."),
    prompt_style: str = typer.Option("think_xml", help="Prompt contract: think_xml | direct_sql."),
    merge_lora: bool = typer.Option(False, help="Merge LoRA adapter into fp16 weights prior to vLLM inference."),
    tp: int = typer.Option(1, help="vLLM tensor_parallel_size (e.g. 2 for FP16 7B/8B across dual T4s)."),
    output: Path | None = typer.Option(None, help="Write JSON eval report to this path."),
) -> None:
    """Evaluate a checkpoint, GGUF model, or 8B API baseline on held-out SQLite queries."""
    from verisql.eval.benchmark import evaluate_split

    report = evaluate_split(
        split_path=split,
        bundle_dir=bundle_dir,
        backend=backend,  # type: ignore[arg-type]
        model_name=model,
        label=label,
        adapter_path=adapter,
        k=k,
        max_tokens=max_tokens,
        limit=limit,
        quantization=quantization,
        output_path=output,
        strip_evidence=strip_evidence,
        prompt_style=prompt_style,
        merge_lora=merge_lora,
        tensor_parallel_size=tp,
    )
    console.print_json(data={"label": report["label"], "metrics": report["metrics"], "by_difficulty": report["by_difficulty"]})


@app.command("leaderboard")
def cmd_leaderboard(
    reports: list[Path] = typer.Argument(..., help="JSON report files produced by `verisql eval`."),
    markdown_out: Path | None = typer.Option(None, help="Optional file to save Markdown table."),
) -> None:
    """Render side-by-side execution accuracy leaderboard across all runs and 8B rivals."""
    from verisql.eval.benchmark import render_leaderboard

    md = render_leaderboard(reports)
    if markdown_out:
        markdown_out.write_text(md + "\n", encoding="utf-8")
        console.print(f"[green]Wrote Markdown table to {markdown_out}[/green]")


@app.command("export-gguf")
def cmd_export_gguf(
    adapter: Path = typer.Option(..., help="Path to winning LoRA adapter directory."),
    output: Path = typer.Option(Path("outputs/gguf"), help="Destination directory for GGUF & Modelfile."),
    quants: str = typer.Option("q4_k_m,q8_0", help="Comma-separated GGUF quantization methods."),
    push_repo: str | None = typer.Option(None, help="Optional Hugging Face repo ID to upload weights."),
) -> None:
    """Merge winning LoRA checkpoint and export Q4_K_M / Q8_0 GGUF + Ollama Modelfile."""
    from verisql.export.to_gguf import export_adapter_to_gguf

    quant_list = [q.strip() for q in quants.split(",") if q.strip()]
    export_adapter_to_gguf(
        adapter_dir=adapter,
        output_dir=output,
        quantizations=quant_list,
        push_repo_id=push_repo,
    )


@app.command("arena")
def cmd_arena(
    db: Path | None = typer.Option(None, help="SQLite DB file (defaults to smoke bundle company_ops.sqlite)."),
    specialist_model: str = typer.Option("verisql-3b", help="Local Ollama model name for VeriSQL-3B GGUF."),
    rival_model: str = typer.Option("llama-3.1-8b-instant", help="8B rival model name (OpenAI API or Ollama)."),
    rival_backend: str = typer.Option("openai", help="Rival backend: openai | ollama."),
) -> None:
    """Launch Tier 1 interactive CLI Arena: VeriSQL-3B GGUF vs vanilla 8B on live SQLite."""
    from verisql.arena import run_arena

    run_arena(
        db_path=db,
        specialist_model=specialist_model,
        rival_model=rival_model,
        rival_backend=rival_backend,
    )


if __name__ == "__main__":
    app()
