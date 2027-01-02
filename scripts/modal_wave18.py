"""Run Wave 18 (Champion Run 5b DAPO-LowKL & Run 3b GRPO-Shaped full OOD, No-Evidence,
BIRD-500, and pass@8 / Maj@8 suite) on Modal L40S GPUs in ~4 minutes.

Saves all evaluation JSON reports directly into `outputs/wave18_results/outputs/eval/`.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import modal

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "outputs" / "wave18_results" / "outputs" / "eval"

app = modal.App("verisql-wave18-champion")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "sqlite3")
    .pip_install(
        "vllm>=0.8.0",
        "sqlglot",
        "typer",
        "rich",
        "pydantic",
        "pyyaml",
        "httpx",
        "huggingface_hub",
        "datasets",
        "tqdm",
    )
    .add_local_dir(REPO_ROOT / "src", remote_path="/app/src")
    .add_local_file(REPO_ROOT / "pyproject.toml", remote_path="/app/pyproject.toml")
    .add_local_dir(
        REPO_ROOT / "outputs" / "wave10_results" / "outputs" / "run_5b_dapo_lowkl" / "final_adapter",
        remote_path="/adapters/run_5b_dapo_lowkl",
        ignore=["ref", "ref/**"],
    )
    .add_local_dir(
        REPO_ROOT / "outputs" / "wave9_results" / "outputs" / "run_3b_grpo_shaped" / "final_adapter",
        remote_path="/adapters/run_3b_grpo_shaped",
        ignore=["ref", "ref/**"],
    )
)


@app.function(
    image=image,
    gpu="L40S",
    timeout=3600,
    cpu=8,
    memory=32768,
)
def run_wave18_shard(shard_id: int) -> dict[str, str]:
    import os

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONPATH"] = "/app/src"
    sys.path.insert(0, "/app/src")

    from verisql.config import SandboxConfig
    from verisql.data.build_bundle import (
        _download_bird_minidev,
        _load_bird_json_examples,
        _process_examples,
        _write_jsonl,
        build_full_bird_dev_eval,
        build_spider_full_and_ood_evals,
    )

    out_root = pathlib.Path("/tmp/wave18_eval")
    out_root.mkdir(parents=True, exist_ok=True)
    mid = "Qwen/Qwen2.5-Coder-3B-Instruct"
    adp_5b = "/adapters/run_5b_dapo_lowkl"
    adp_3b = "/adapters/run_3b_grpo_shaped"

    if shard_id == 0:
        # Shard 0: Spider-1034, Spider-DK, Spider-Syn, Spider-Realistic (Run 5b) + Spider-1034 (Run 3b) + BIRD-1534 No-Evidence (Run 5b)
        ood_paths = build_spider_full_and_ood_evals("/tmp/spider_ood_cache", "/tmp/spider_ood_bundle")
        ood_bundle = "/tmp/spider_ood_bundle"
        bird1534_jsonl = str(build_full_bird_dev_eval("/tmp/bird_fulldev_cache", "/tmp/bird_fulldev_bundle"))
        bird1534_bundle = "/tmp/bird_fulldev_bundle"
        jobs = [
            ("spider1034_Run5b-DAPO-LowKL-3B.json", str(ood_paths["spider1034"]), ood_bundle, "Run5b-DAPO-LowKL-3B", adp_5b, []),
            ("spider_dk_Run5b-DAPO-LowKL-3B.json", str(ood_paths["spider_dk"]), ood_bundle, "Run5b-DAPO-LowKL-3B", adp_5b, []),
            ("spider_syn_Run5b-DAPO-LowKL-3B.json", str(ood_paths["spider_syn"]), ood_bundle, "Run5b-DAPO-LowKL-3B", adp_5b, []),
            ("spider_realistic_Run5b-DAPO-LowKL-3B.json", str(ood_paths["spider_realistic"]), ood_bundle, "Run5b-DAPO-LowKL-3B", adp_5b, []),
            ("noevid_bird1534_Run5b-DAPO-LowKL-3B.json", bird1534_jsonl, bird1534_bundle, "Run5b-DAPO-LowKL-3B-NoEvidence", adp_5b, ["--strip-evidence"]),
            ("spider1034_Run3b-GRPO-Shaped-3B.json", str(ood_paths["spider1034"]), ood_bundle, "Run3b-GRPO-Shaped-3B", adp_3b, []),
        ]
    else:
        # Shard 1: Full BIRD-500 (Run 5b & Run 3b) + BIRD-500 pass@8 (Run 5b) + Full BIRD-1534 Maj@8 / pass@8 (Run 5b)
        bird1534_jsonl = str(build_full_bird_dev_eval("/tmp/bird_fulldev_cache", "/tmp/bird_fulldev_bundle"))
        bird1534_bundle = "/tmp/bird_fulldev_bundle"
        bird500_dir = pathlib.Path("/tmp/bird500_bundle")
        bird500_dir.mkdir(parents=True, exist_ok=True)
        json_path, db_root = _download_bird_minidev(pathlib.Path("/tmp/bird_cache"))
        raw_bird = _load_bird_json_examples(json_path, db_root, "bird_minidev")
        bird_recs, _ = _process_examples(
            raw_bird,
            bird500_dir,
            max_db_size_mb=5000,
            sample_rows=2,
            max_cell_chars=48,
            sandbox_cfg=SandboxConfig(max_workers=8, max_vm_steps=20_000_000, timeout_seconds=10.0),
            schema_cache={},
        )
        _write_jsonl(bird500_dir / "eval_bird_full500.jsonl", bird_recs)
        bird500_jsonl = str(bird500_dir / "eval_bird_full500.jsonl")
        bird500_bundle = str(bird500_dir)
        jobs = [
            ("bird500_Run5b-DAPO-LowKL-3B.json", bird500_jsonl, bird500_bundle, "Run5b-DAPO-LowKL-3B", adp_5b, []),
            ("bird500_Run3b-GRPO-Shaped-3B.json", bird500_jsonl, bird500_bundle, "Run3b-GRPO-Shaped-3B", adp_3b, []),
            ("bird500_pass8_Run5b-DAPO-LowKL-3B.json", bird500_jsonl, bird500_bundle, "Run5b-DAPO-LowKL-3B", adp_5b, ["-k", "8", "--temperature", "0.6"]),
            ("bird1534_maj8_Run5b-DAPO-LowKL-3B.json", bird1534_jsonl, bird1534_bundle, "Run5b-DAPO-LowKL-3B", adp_5b, ["-k", "8", "--temperature", "0.6"]),
        ]

    results: dict[str, str] = {}
    for fname, sp, bd, lbl, adp, extra in jobs:
        out_p = out_root / fname
        cmd = [
            sys.executable, "-m", "verisql.cli", "eval",
            "--split", sp,
            "--bundle-dir", bd,
            "--backend", "vllm",
            "--model", mid,
            "--adapter", adp,
            "--label", lbl,
            "--output", str(out_p),
        ] + extra
        proc = subprocess.run(cmd, env={**os.environ, "PYTHONPATH": "/app/src"}, capture_output=True, text=True)
        if proc.returncode == 0 and out_p.exists():
            data = json.loads(out_p.read_text(encoding="utf-8"))
            data["hardware"] = "Modal L40S"
            m = data["metrics"]
            print(
                f"[Shard {shard_id}] {fname}: EX={m['ex_at_1']*100:.2f}% | "
                f"SetEX={m['bird_set_ex_at_1']*100:.2f}% | pass={m.get('pass_at_k')} | Maj8={m.get('bird_set_maj_at_8')}"
            )
            results[fname] = json.dumps(data)
        else:
            print(f"[Shard {shard_id} FAILED] {fname}:\n{proc.stderr[-1000:]}")
    return results


@app.local_entrypoint()
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Run both shards concurrently on 2 Modal L40S GPUs!
    for shard_res in run_wave18_shard.map([0, 1]):
        for fname, payload in shard_res.items():
            target = OUT_DIR / fname
            target.write_text(payload, encoding="utf-8")
            print(f"Saved -> {target}")
