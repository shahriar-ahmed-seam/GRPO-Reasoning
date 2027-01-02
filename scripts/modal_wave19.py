"""Run Wave 19 complete suite on Modal (2x L40S + 1x Tesla T4) with persistent Modal Volume
so local WiFi blips never interrupt execution (~5-7 minutes total):
- Shard 0 (L40S): Base-3B direct_sql pass@8 & Maj@8 (BIRD-1534) + Spider-1034 for Run1b, Run4b, Run6b, Run2b
- Shard 1 (L40S): Champion Run5b-DAPO-LowKL pass@8 & Maj@8 (BIRD-1534, merged FP16)
- Shard 2 (T4):   Authentic single-GPU NVIDIA Tesla T4 Merged-LoRA latency for Run5b on Spider-1034 & BIRD-1534
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import modal

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "outputs" / "wave19_results" / "outputs" / "eval"

app = modal.App("verisql-wave19-bulletproof")
vol = modal.Volume.from_name("verisql-wave19-out", create_if_missing=True)

# Keep identical image spec so Modal reuses the cached image immediately!
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "sqlite3")
    .pip_install(
        "vllm>=0.8.0",
        "peft",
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
        REPO_ROOT / "outputs" / "wave9_results" / "outputs" / "run_4b_drgrpo_sparse" / "final_adapter",
        remote_path="/adapters/run_4b_drgrpo_sparse",
        ignore=["ref", "ref/**"],
    )
    .add_local_dir(
        REPO_ROOT / "outputs" / "wave10_results" / "outputs" / "run_1b_sft_1ep" / "final_adapter",
        remote_path="/adapters/run_1b_sft_1ep_w10",
        ignore=["ref", "ref/**"],
    )
    .add_local_dir(
        REPO_ROOT / "outputs" / "wave10_results" / "outputs" / "run_6b_sft1ep_drgrpo" / "final_adapter",
        remote_path="/adapters/run_6b_sft1ep_drgrpo",
        ignore=["ref", "ref/**"],
    )
    .add_local_dir(
        REPO_ROOT / "outputs" / "wave13_results" / "outputs" / "run_1b_sft_1ep" / "final_adapter",
        remote_path="/adapters/run_1b_sft_1ep_w13",
        ignore=["ref", "ref/**"],
    )
    .add_local_dir(
        REPO_ROOT / "outputs" / "wave13_results" / "outputs" / "run_2b_sft1ep_dpo" / "final_adapter",
        remote_path="/adapters/run_2b_sft1ep_dpo",
        ignore=["ref", "ref/**"],
    )
)


def _merge_fp16(base_id: str, adapter_dir: str, out_dir: str) -> str:
    import gc

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Merging {adapter_dir} -> {out_dir} (FP16)...", flush=True)
    tok = AutoTokenizer.from_pretrained(base_id)
    base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.float16, device_map="cpu")
    merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    pathlib.Path(out_dir).mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    del merged, base
    gc.collect()
    return out_dir


def _run_jobs(jobs: list[tuple], hardware_tag: str, tag_prefix: str) -> list[str]:
    import os

    vol_root = pathlib.Path("/vol")
    vol_root.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for fname, sp, bd, lbl, model_id, adp, extra in jobs:
        out_p = vol_root / fname
        if out_p.exists():
            print(f"[{tag_prefix}] Skipping already-saved {fname}", flush=True)
            saved.append(fname)
            continue
        tmp_p = pathlib.Path("/tmp") / fname
        cmd = [
            sys.executable,
            "-m",
            "verisql.cli",
            "eval",
            "--split",
            sp,
            "--bundle-dir",
            bd,
            "--backend",
            "vllm",
            "--model",
            model_id,
            "--label",
            lbl,
            "--output",
            str(tmp_p),
        ] + extra
        if adp:
            cmd += ["--adapter", adp]
        print(f"[{tag_prefix}] Starting {fname}...", flush=True)
        proc = subprocess.run(cmd, env={**os.environ, "PYTHONPATH": "/app/src"}, capture_output=True, text=True)
        if proc.returncode == 0 and tmp_p.exists():
            data = json.loads(tmp_p.read_text(encoding="utf-8"))
            data["hardware"] = hardware_tag
            out_p.write_text(json.dumps(data), encoding="utf-8")
            vol.commit()
            m = data["metrics"]
            print(
                f"[{tag_prefix} DONE] {fname}: EX={m['ex_at_1']*100:.2f}% | "
                f"SetEX={m['bird_set_ex_at_1']*100:.2f}% | Maj8={m.get('bird_set_maj_at_8')} | "
                f"passSet={m.get('bird_set_pass_at_k')} | MedLat={m.get('median_latency_ms')}ms",
                flush=True,
            )
            saved.append(fname)
        else:
            print(f"[{tag_prefix} FAILED] {fname}:\n{proc.stderr[-1200:]}", flush=True)
    return saved


@app.function(image=image, gpu="L40S", timeout=3600, cpu=8, memory=32768, volumes={"/vol": vol})
def run_l40s_shard(shard_id: int) -> list[str]:
    import os

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONPATH"] = "/app/src"
    sys.path.insert(0, "/app/src")
    from verisql.data.build_bundle import build_full_bird_dev_eval, build_spider_full_and_ood_evals

    mid = "Qwen/Qwen2.5-Coder-3B-Instruct"
    if shard_id == 0:
        bird1534_jsonl = str(build_full_bird_dev_eval("/tmp/bird_fulldev_cache", "/tmp/bird_fulldev_bundle"))
        bird1534_bundle = "/tmp/bird_fulldev_bundle"
        ood_paths = build_spider_full_and_ood_evals("/tmp/spider_ood_cache", "/tmp/spider_ood_bundle")
        sp1034_jsonl = str(ood_paths["spider1034"])
        sp1034_bundle = "/tmp/spider_ood_bundle"
        merged_1b_w10 = _merge_fp16(mid, "/adapters/run_1b_sft_1ep_w10", "/tmp/sft_1ep_w10_merged")
        merged_1b_w13 = _merge_fp16(mid, "/adapters/run_1b_sft_1ep_w13", "/tmp/sft_1ep_w13_merged")
        jobs = [
            (
                "maj8_directsql_bird1534_Base-Qwen2.5-Coder-3B.json",
                bird1534_jsonl,
                bird1534_bundle,
                "Base-Qwen2.5-Coder-3B-DirectSQL",
                mid,
                None,
                ["--prompt-style", "direct_sql", "--k", "8"],
            ),
            ("spider1034_Run1b-SFT-1ep-3B.json", sp1034_jsonl, sp1034_bundle, "Run1b-SFT-1ep-3B", mid, "/adapters/run_1b_sft_1ep_w10", []),
            ("spider1034_Run4b-DrGRPO-Sparse-3B.json", sp1034_jsonl, sp1034_bundle, "Run4b-DrGRPO-Sparse-3B", mid, "/adapters/run_4b_drgrpo_sparse", []),
            ("spider1034_Run6b-SFT1ep+DrGRPO-3B.json", sp1034_jsonl, sp1034_bundle, "Run6b-SFT1ep+DrGRPO-3B", merged_1b_w10, "/adapters/run_6b_sft1ep_drgrpo", []),
            ("spider1034_Run2b-SFT1ep-DPO-3B.json", sp1034_jsonl, sp1034_bundle, "Run2b-SFT1ep-DPO-3B", merged_1b_w13, "/adapters/run_2b_sft1ep_dpo", []),
        ]
    else:
        bird1534_jsonl = str(build_full_bird_dev_eval("/tmp/bird_fulldev_cache", "/tmp/bird_fulldev_bundle"))
        bird1534_bundle = "/tmp/bird_fulldev_bundle"
        merged_5b = _merge_fp16(mid, "/adapters/run_5b_dapo_lowkl", "/tmp/run5b_merged")
        jobs = [
            ("maj8_bird1534_Run5b-DAPO-LowKL-3B.json", bird1534_jsonl, bird1534_bundle, "Run5b-DAPO-LowKL-3B", merged_5b, None, ["--k", "8"]),
        ]
    return _run_jobs(jobs, "Modal L40S", f"L40S-{shard_id}")


@app.function(image=image, gpu="T4", timeout=3600, cpu=4, memory=24576, volumes={"/vol": vol})
def run_t4_mergedlora() -> list[str]:
    import os

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONPATH"] = "/app/src"
    sys.path.insert(0, "/app/src")
    subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"], check=False)
    from verisql.data.build_bundle import build_full_bird_dev_eval, build_spider_full_and_ood_evals

    mid = "Qwen/Qwen2.5-Coder-3B-Instruct"
    bird1534_jsonl = str(build_full_bird_dev_eval("/tmp/bird_fulldev_cache", "/tmp/bird_fulldev_bundle"))
    bird1534_bundle = "/tmp/bird_fulldev_bundle"
    ood_paths = build_spider_full_and_ood_evals("/tmp/spider_ood_cache", "/tmp/spider_ood_bundle")
    sp1034_jsonl = str(ood_paths["spider1034"])
    sp1034_bundle = "/tmp/spider_ood_bundle"
    merged_5b = _merge_fp16(mid, "/adapters/run_5b_dapo_lowkl", "/tmp/run5b_merged")
    jobs = [
        ("mergedlora_spider1034_Run5b-DAPO-LowKL-3B.json", sp1034_jsonl, sp1034_bundle, "Run5b-DAPO-LowKL-3B-MergedLoRA", merged_5b, None, ["--merge-lora"]),
        ("mergedlora_bird1534_Run5b-DAPO-LowKL-3B.json", bird1534_jsonl, bird1534_bundle, "Run5b-DAPO-LowKL-3B-MergedLoRA", merged_5b, None, ["--merge-lora"]),
    ]
    return _run_jobs(jobs, "Tesla T4", "T4-MergedLoRA")


@app.local_entrypoint()
def main() -> None:
    f0 = run_l40s_shard.spawn(0)
    f1 = run_l40s_shard.spawn(1)
    f2 = run_t4_mergedlora.spawn()
    r0, r1, r2 = f0.get(), f1.get(), f2.get()
    print("All 3 Modal shards finished:", r0 + r1 + r2, flush=True)
