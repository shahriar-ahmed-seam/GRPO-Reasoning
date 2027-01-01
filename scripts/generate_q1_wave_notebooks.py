"""Generate all de-confounded Q1 / TMLR Kaggle Dual-T4 notebooks (Waves 8a, 8b, 9, 10, 11a, 11b, 12a, 12b)."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
KAGGLE_DIR = REPO_ROOT / "kaggle"


def _nb_skeleton(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.strip().splitlines()]}


def _code_cell(code: str) -> dict:
    lines = code.strip().splitlines()
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + ("\n" if i < len(lines) - 1 else "") for i, line in enumerate(lines)],
    }


INSTALL_CELL = """
%%capture
!pip install -q --upgrade pip
!pip install -q "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
!pip install -q --no-deps trl peft accelerate bitsandbytes
!pip install -q vllm sqlglot wandb typer rich pydantic pyyaml httpx huggingface_hub datasets
"""

CLONE_CELL = """
import os, pathlib, subprocess, sys
os.environ["WANDB_DIR"] = "/kaggle/working/outputs/wandb"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
pathlib.Path("/kaggle/working/outputs/wandb").mkdir(parents=True, exist_ok=True)
pathlib.Path("/kaggle/working/outputs/eval").mkdir(parents=True, exist_ok=True)

workdir = pathlib.Path("/tmp/GRPO-Reasoning")
if not workdir.exists():
    subprocess.run(["git", "clone", "https://github.com/shahriar-ahmed-seam/GRPO-Reasoning.git", str(workdir)], check=True)
else:
    subprocess.run(["git", "-C", str(workdir), "pull", "--ff-only"], check=True)
%cd /tmp/GRPO-Reasoning
!ln -sfn /kaggle/working/outputs /tmp/GRPO-Reasoning/outputs
!pip install -q --no-deps -e .
sys.path.insert(0, "/tmp/GRPO-Reasoning/src")
!nvidia-smi --query-gpu=index,name,memory.total --format=csv
"""


def _write_wave(
    folder_name: str,
    slug: str,
    owner: str,
    cells: list[dict],
    datasets: list[str],
) -> None:
    wdir = KAGGLE_DIR / folder_name
    wdir.mkdir(parents=True, exist_ok=True)
    (wdir / "notebook.ipynb").write_text(json.dumps(_nb_skeleton(cells), indent=1), encoding="utf-8")
    meta = {
        "id": f"{owner}/{slug}",
        "title": slug,
        "code_file": "notebook.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": datasets,
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (wdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def _dual_train_and_eval_cells(
    title_md: str,
    cfg_gpu0: str,
    cfg_gpu1: str,
    run_ids: list[str],
    eval_specs: list[tuple[str, str, str | None]],
) -> list[dict]:
    train_code = f"""
!bash kaggle/launch_dual_t4.sh {cfg_gpu0} {cfg_gpu1}
"""
    specs_repr = json.dumps(eval_specs, indent=2)
    rids_repr = json.dumps(run_ids)
    eval_code = f"""
import concurrent.futures, json, os, pathlib, shutil, subprocess, sys
sys.path.insert(0, "/tmp/GRPO-Reasoning/src")
from verisql.config import load_run_config
from verisql.data.build_bundle import build_full_bird_dev_eval

bundle_dir = str(load_run_config("{cfg_gpu0}").data.resolve_bundle_dir())
for rid in {rids_repr}:
    out_root = pathlib.Path("/kaggle/working/outputs") / rid
    for ckpt in out_root.glob("checkpoint-*"):
        if (out_root / "final_adapter").exists():
            shutil.rmtree(ckpt, ignore_errors=True)
    # Strip unused TRL ref/ duplicate weights inside final_adapter to save output quota
    ref_dir = out_root / "final_adapter" / "ref"
    if ref_dir.exists():
        shutil.rmtree(ref_dir, ignore_errors=True)

bird1534_jsonl = str(build_full_bird_dev_eval("/tmp/bird_fulldev_cache", "/tmp/bird_fulldev_bundle"))
SPECS = {specs_repr}

SPLITS = [
    ("spider", f"{{bundle_dir}}/eval_spider_dev.jsonl", bundle_dir),
    ("bird", f"{{bundle_dir}}/eval_bird_minidev.jsonl", bundle_dir),
    ("bird1534", bird1534_jsonl, "/tmp/bird_fulldev_bundle"),
]

tasks = []
for split_tag, split_path, b_root in SPLITS:
    for label, model_id, adapter in SPECS:
        if adapter and not pathlib.Path(adapter).exists():
            print(f"Skipping missing adapter: {{adapter}}")
            continue
        tasks.append((split_tag, split_path, b_root, label, model_id, adapter))

def _run_eval_worker(gpu_id: int, worker_tasks: list):
    env = {{**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_id)}}
    for split_tag, split_path, b_root, label, model_id, adapter in worker_tasks:
        out_json = f"/kaggle/working/outputs/eval/{{split_tag}}_{{label}}.json"
        cmd = [
            "verisql", "eval",
            "--split", split_path,
            "--bundle-dir", b_root,
            "--backend", "vllm",
            "--model", model_id,
            "--label", label,
            "--output", out_json,
        ]
        if adapter:
            cmd += ["--adapter", adapter]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode == 0:
            rep = json.loads(pathlib.Path(out_json).read_text())
            m = rep["metrics"]
            print(f"[GPU{{gpu_id}} {{split_tag}}] {{label}}: EX={{m['ex_at_1']*100:.2f}}% | BIRDSet={{m['bird_set_ex_at_1']*100:.2f}}% | Tok={{m['mean_output_tokens']}}")
        else:
            print(f"[GPU{{gpu_id}} FAILED {{split_tag}}] {{label}}:\\n{{proc.stderr[-900:]}}")

gpu0_tasks = [t for i, t in enumerate(tasks) if i % 2 == 0]
gpu1_tasks = [t for i, t in enumerate(tasks) if i % 2 == 1]
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    f0 = pool.submit(_run_eval_worker, 0, gpu0_tasks)
    f1 = pool.submit(_run_eval_worker, 1, gpu1_tasks)
    f0.result()
    f1.result()
"""
    return [_md_cell(title_md), _code_cell(INSTALL_CELL), _code_cell(CLONE_CELL), _code_cell(train_code), _code_cell(eval_code)]


def main() -> None:
    base_ds = ["shahriarahmedseam/verisql-sqlite-bundle"]

    # 1. Wave 8a: Anti-Reward-Hacking No-Gate Ablation + Qwen-1.5B Scale
    _write_wave(
        "wave8_nogate_and_1p5b",
        "verisql-wave8-nogate-and-1p5b",
        "shahhriarahmedseam",
        _dual_train_and_eval_cells(
            "# VeriSQL Wave 8a: Anti-Reward-Hacking No-Gate Ablation + Qwen2.5-Coder-1.5B Scaling",
            "configs/run_9_drgrpo_nogate.yaml",
            "configs/run_10_qwen1p5b_drgrpo.yaml",
            ["run_9_drgrpo_nogate", "run_10_qwen1p5b_drgrpo"],
            [
                ("Run9-DrGRPO-NoGate-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", "/kaggle/working/outputs/run_9_drgrpo_nogate/final_adapter"),
                ("Base-Qwen2.5-Coder-1.5B", "Qwen/Qwen2.5-Coder-1.5B-Instruct", None),
                ("Run10-DrGRPO-Shaped-1.5B", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "/kaggle/working/outputs/run_10_qwen1p5b_drgrpo/final_adapter"),
            ],
        ),
        base_ds,
    )

    # 2. Wave 8b: Leave-One-Out Reward Component Ablations (w/o R_sig, w/o R_eff)
    _write_wave(
        "wave8b_reward_ablations",
        "verisql-wave8b-reward-ablations",
        "shahhriarahmedseam",
        _dual_train_and_eval_cells(
            "# VeriSQL Wave 8b: Leave-One-Out Reward Component Ablations (w/o R_sig & w/o R_eff)",
            "configs/run_9b_drgrpo_nosig.yaml",
            "configs/run_9c_drgrpo_noeff.yaml",
            ["run_9b_drgrpo_nosig", "run_9c_drgrpo_noeff"],
            [
                ("Run9b-DrGRPO-NoSig-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", "/kaggle/working/outputs/run_9b_drgrpo_nosig/final_adapter"),
                ("Run9c-DrGRPO-NoEff-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", "/kaggle/working/outputs/run_9c_drgrpo_noeff/final_adapter"),
            ],
        ),
        base_ds,
    )

    # 3. Wave 9: De-Confounding Single-Variable Controls (Run 3b GRPO-Shaped & Run 4b Dr.GRPO-Sparse at beta=0.001)
    _write_wave(
        "wave9_deconfound_norm_and_shaping",
        "verisql-wave9-deconfound-norm-shaping",
        "shahriarseam",
        _dual_train_and_eval_cells(
            "# VeriSQL Wave 9: Single-Variable Factorial De-Confounding (Run 3b GRPO-Shaped & Run 4b Dr.GRPO-Sparse, beta=0.001)",
            "configs/run_3b_grpo_shaped.yaml",
            "configs/run_4b_drgrpo_sparse.yaml",
            ["run_3b_grpo_shaped", "run_4b_drgrpo_sparse"],
            [
                ("Run3b-GRPO-Shaped-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", "/kaggle/working/outputs/run_3b_grpo_shaped/final_adapter"),
                ("Run4b-DrGRPO-Sparse-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", "/kaggle/working/outputs/run_4b_drgrpo_sparse/final_adapter"),
            ],
        ),
        base_ds,
    )

    # 4. Wave 10: Run 5b DAPO-LowKL (GPU 0) + 1-Epoch Un-Collapsed SFT -> Run 6b Dr.GRPO (GPU 1)
    wave10_train = """
import concurrent.futures, gc, os, pathlib, shutil, subprocess, sys
sys.path.insert(0, "/tmp/GRPO-Reasoning/src")

def run_gpu0_dapo_lowkl():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    with open("/kaggle/working/outputs/run_5b_dapo_lowkl.log", "w") as lf:
        subprocess.run(["verisql", "train", "--config", "configs/run_5b_dapo_lowkl.yaml", "--no-auto-resume"], env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)

def run_gpu1_sft1ep_then_drgrpo():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    with open("/kaggle/working/outputs/run_1b_sft_1ep.log", "w") as lf:
        subprocess.run(["verisql", "train", "--config", "configs/run_1b_sft_1ep.yaml", "--no-auto-resume"], env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)
    # Merge 1-epoch SFT on GPU 1 in clean subprocess so GPU memory is 100% freed afterwards
    merge_py = (
        "import gc, torch; from unsloth import FastLanguageModel; "
        "m, t = FastLanguageModel.from_pretrained('/kaggle/working/outputs/run_1b_sft_1ep/final_adapter', max_seq_length=3072, load_in_4bit=True); "
        "m.save_pretrained_merged('/tmp/sft_1ep_merged', t, save_method='merged_16bit')"
    )
    subprocess.run([sys.executable, "-c", merge_py], env=env, check=True)
    with open("/kaggle/working/outputs/run_6b_sft1ep_drgrpo.log", "w") as lf:
        subprocess.run(["verisql", "train", "--config", "configs/run_6b_sft1ep_drgrpo.yaml", "--no-auto-resume"], env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)

with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    f0 = pool.submit(run_gpu0_dapo_lowkl)
    f1 = pool.submit(run_gpu1_sft1ep_then_drgrpo)
    f0.result()
    f1.result()
"""
    wave10_cells = _dual_train_and_eval_cells(
        "# VeriSQL Wave 10: Run 5b DAPO-LowKL (beta=0.001) + Un-Collapsed 1-Epoch SFT -> Run 6b Dr.GRPO",
        "configs/run_5b_dapo_lowkl.yaml",
        "configs/run_6b_sft1ep_drgrpo.yaml",
        ["run_5b_dapo_lowkl", "run_1b_sft_1ep", "run_6b_sft1ep_drgrpo"],
        [
            ("Run5b-DAPO-LowKL-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", "/kaggle/working/outputs/run_5b_dapo_lowkl/final_adapter"),
            ("Run1b-SFT-1ep-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", "/kaggle/working/outputs/run_1b_sft_1ep/final_adapter"),
            ("Run6b-SFT1ep+DrGRPO-3B", "/tmp/sft_1ep_merged", "/kaggle/working/outputs/run_6b_sft1ep_drgrpo/final_adapter"),
        ],
    )
    wave10_cells[3] = _code_cell(wave10_train)
    _write_wave(
        "wave10_dapo_lowkl_and_sft1ep",
        "verisql-wave10-dapo-lowkl-sft1ep",
        "shahriarseam",
        wave10_cells,
        base_ds,
    )

    # 5. Wave 11a: Multi-Seed Replication (Seeds 101 & 202 for Run 4 Dr.GRPO-Shaped)
    _write_wave(
        "wave11a_multiseed_shaped",
        "verisql-wave11a-multiseed-shaped",
        "liuruyan21",
        _dual_train_and_eval_cells(
            "# VeriSQL Wave 11a: Multi-Seed Stability Replication — Run 4 Dr.GRPO-Shaped (Seeds 101 & 202)",
            "configs/run_4_drgrpo_shaped_s101.yaml",
            "configs/run_4_drgrpo_shaped_s202.yaml",
            ["run_4_drgrpo_shaped_s101", "run_4_drgrpo_shaped_s202"],
            [
                ("Run4-DrGRPO-Shaped-3B-s101", "Qwen/Qwen2.5-Coder-3B-Instruct", "/kaggle/working/outputs/run_4_drgrpo_shaped_s101/final_adapter"),
                ("Run4-DrGRPO-Shaped-3B-s202", "Qwen/Qwen2.5-Coder-3B-Instruct", "/kaggle/working/outputs/run_4_drgrpo_shaped_s202/final_adapter"),
            ],
        ),
        base_ds,
    )

    # 6. Wave 11b: Multi-Seed Replication (Seeds 101 & 202 for Run 4b Dr.GRPO-Sparse)
    _write_wave(
        "wave11b_multiseed_sparse",
        "verisql-wave11b-multiseed-sparse",
        "liuruyan21",
        _dual_train_and_eval_cells(
            "# VeriSQL Wave 11b: Multi-Seed Stability Replication — Run 4b Dr.GRPO-Sparse (Seeds 101 & 202)",
            "configs/run_4b_drgrpo_sparse_s101.yaml",
            "configs/run_4b_drgrpo_sparse_s202.yaml",
            ["run_4b_drgrpo_sparse_s101", "run_4b_drgrpo_sparse_s202"],
            [
                ("Run4b-DrGRPO-Sparse-3B-s101", "Qwen/Qwen2.5-Coder-3B-Instruct", "/kaggle/working/outputs/run_4b_drgrpo_sparse_s101/final_adapter"),
                ("Run4b-DrGRPO-Sparse-3B-s202", "Qwen/Qwen2.5-Coder-3B-Instruct", "/kaggle/working/outputs/run_4b_drgrpo_sparse_s202/final_adapter"),
            ],
        ),
        base_ds,
    )

    # 7. Wave 12a: Full BIRD-Dev (n = 1,534, 98.9% statistical power!) + With/Without Evidence + Qwen2.5-Coder-7B-Instruct + Think2SQL-7B
    wave12a_eval = """
import concurrent.futures, json, os, pathlib, subprocess, sys
sys.path.insert(0, "/tmp/GRPO-Reasoning/src")
from verisql.config import load_run_config
from verisql.data.build_bundle import build_full_bird_dev_eval

spider_bundle = str(load_run_config("configs/run_1_sft.yaml").data.resolve_bundle_dir())
bird1534_jsonl = str(build_full_bird_dev_eval("/tmp/bird_fulldev_cache", "/tmp/bird_fulldev_bundle"))
bird1534_bundle = "/tmp/bird_fulldev_bundle"

def find_adapter(key: str) -> str | None:
    for p in sorted(pathlib.Path("/kaggle/input").rglob("adapter_config.json")):
        if key in str(p.parent):
            return str(p.parent)
    return None

ADAPTERS = {
    "sft": find_adapter("run_1_sft"),
    "dpo": find_adapter("run_2_dpo"),
    "sparse": find_adapter("run_3_grpo_sparse"),
    "drgrpo": find_adapter("run_4_drgrpo_shaped"),
    "dapo": find_adapter("run_5_dapo_highkl"),
}
print("Resolved trained adapters:", ADAPTERS)

MODELS = [
    ("Base-Qwen2.5-Coder-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", None, None),
    ("Run1-SFT-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", ADAPTERS["sft"], None),
    ("Run2-DPO-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", ADAPTERS["dpo"], None),
    ("Run3-GRPO-Sparse-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", ADAPTERS["sparse"], None),
    ("Run4-DrGRPO-Shaped-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", ADAPTERS["drgrpo"], None),
    ("Run5-DAPO-HighKL-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", ADAPTERS["dapo"], None),
    ("Vanilla-Qwen2.5-Coder-7B", "unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit", None, "bitsandbytes"),
    ("Vanilla-Qwen2.5-7B", "unsloth/Qwen2.5-7B-Instruct-bnb-4bit", None, "bitsandbytes"),
    ("Vanilla-Llama-3.1-8B", "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", None, "bitsandbytes"),
]

JOBS = []
# 1. Full BIRD-Dev (n = 1,534) WITH official evidence across all 9 models
for lbl, mid, adp, q in MODELS:
    if lbl.startswith("Run") and not adp:
        continue
    JOBS.append((f"bird1534_{lbl}.json", bird1534_jsonl, bird1534_bundle, lbl, mid, adp, q, []))

# 2. Spider-Dev & BIRD Mini-Dev for newly added fair code-specialized baseline Vanilla-Qwen2.5-Coder-7B
JOBS.append(("spider_Vanilla-Qwen2.5-Coder-7B.json", f"{spider_bundle}/eval_spider_dev.jsonl", spider_bundle, "Vanilla-Qwen2.5-Coder-7B", "unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit", None, "bitsandbytes", []))
JOBS.append(("bird_Vanilla-Qwen2.5-Coder-7B.json", f"{spider_bundle}/eval_bird_minidev.jsonl", spider_bundle, "Vanilla-Qwen2.5-Coder-7B", "unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit", None, "bitsandbytes", []))

# 3. Full BIRD-Dev (n = 1,534) WITHOUT evidence hints (--strip-evidence stress test) across core models
for lbl, mid, adp, q in MODELS:
    if lbl in ("Base-Qwen2.5-Coder-3B", "Run1-SFT-3B", "Run3-GRPO-Sparse-3B", "Run4-DrGRPO-Shaped-3B", "Vanilla-Qwen2.5-Coder-7B"):
        if lbl.startswith("Run") and not adp:
            continue
        JOBS.append((f"noevid_bird1534_{lbl}.json", bird1534_jsonl, bird1534_bundle, f"{lbl}-NoEvidence", mid, adp, q, ["--strip-evidence"]))

def _worker(gpu_id: int, subset: list):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_id)}
    for fname, sp, bd, lbl, mid, adp, q, extra in subset:
        out_p = f"/kaggle/working/outputs/eval/{fname}"
        cmd = ["verisql", "eval", "--split", sp, "--bundle-dir", bd, "--backend", "vllm", "--model", mid, "--label", lbl, "--output", out_p] + extra
        if adp:
            cmd += ["--adapter", adp]
        if q:
            cmd += ["--quantization", q]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode == 0:
            m = json.loads(pathlib.Path(out_p).read_text())["metrics"]
            print(f"[GPU{gpu_id}] {fname}: SetEX={m['bird_set_ex_at_1']*100:.2f}% | MultiEX={m['ex_at_1']*100:.2f}% | Tok={m['mean_output_tokens']} | Tok/s={m['tokens_per_sec']}")
        else:
            print(f"[GPU{gpu_id} FAILED] {fname}:\\n{proc.stderr[-900:]}")

with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    f0 = pool.submit(_worker, 0, [j for i, j in enumerate(JOBS) if i % 2 == 0])
    f1 = pool.submit(_worker, 1, [j for i, j in enumerate(JOBS) if i % 2 == 1])
    f0.result()
    f1.result()
"""
    _write_wave(
        "wave12a_bird1534_power_and_coder7b",
        "verisql-wave12a-bird1534-coder7b",
        "petronumee",
        [
            _md_cell("# VeriSQL Wave 12a: Full BIRD-Dev (n = 1,534, 98.9% Power) + Evidence Ablation + Qwen2.5-Coder-7B"),
            _code_cell(INSTALL_CELL),
            _code_cell(CLONE_CELL),
            _code_cell(wave12a_eval),
        ],
        ["shahriarahmedseam/verisql-sqlite-bundle", "shahriarahmedseam/verisql-trained-adapters"],
    )

    # 8. Wave 12b: Unfiltered Spider-Dev (1,034) + Spider-DK/Syn/Realistic + Prompt/MaxTokens/MergedLoRA/Maj@8 Audit
    wave12b_eval = """
import concurrent.futures, json, os, pathlib, subprocess, sys
sys.path.insert(0, "/tmp/GRPO-Reasoning/src")
from verisql.config import load_run_config
from verisql.data.build_bundle import build_spider_full_and_ood_evals

orig_bundle = str(load_run_config("configs/run_1_sft.yaml").data.resolve_bundle_dir())
ood_paths = build_spider_full_and_ood_evals("/tmp/spider_ood_cache", "/tmp/spider_ood_bundle")
ood_bundle = "/tmp/spider_ood_bundle"

def find_adapter(key: str) -> str | None:
    for p in sorted(pathlib.Path("/kaggle/input").rglob("adapter_config.json")):
        if key in str(p.parent):
            return str(p.parent)
    return None

ADAPTERS = {
    "sft": find_adapter("run_1_sft"),
    "dpo": find_adapter("run_2_dpo"),
    "sparse": find_adapter("run_3_grpo_sparse"),
    "drgrpo": find_adapter("run_4_drgrpo_shaped"),
    "dapo": find_adapter("run_5_dapo_highkl"),
}

CORE_MODELS = [
    ("Base-Qwen2.5-Coder-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", None, None),
    ("Run1-SFT-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", ADAPTERS["sft"], None),
    ("Run2-DPO-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", ADAPTERS["dpo"], None),
    ("Run3-GRPO-Sparse-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", ADAPTERS["sparse"], None),
    ("Run4-DrGRPO-Shaped-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", ADAPTERS["drgrpo"], None),
    ("Run5-DAPO-HighKL-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", ADAPTERS["dapo"], None),
    ("Vanilla-Qwen2.5-Coder-7B", "unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit", None, "bitsandbytes"),
    ("Vanilla-Llama-3.1-8B", "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", None, "bitsandbytes"),
]

JOBS = []
# 1. Unfiltered Spider-Dev (1,034) + Spider-DK (535) + Spider-Syn (1,034) + Spider-Realistic (508)
for split_tag, sp_path in ood_paths.items():
    for lbl, mid, adp, q in CORE_MODELS:
        if lbl.startswith("Run") and not adp:
            continue
        JOBS.append((f"{split_tag}_{lbl}.json", str(sp_path), ood_bundle, lbl, mid, adp, q, []))

# 2. Fair Untuned Baseline Calibration: max_tokens=1024 AND direct_sql prompt style on Spider-1034 & BIRD-334
for calib_tag, extra_flags in [("max1024", ["--max-tokens", "1024"]), ("directsql", ["--max-tokens", "1024", "--prompt-style", "direct_sql"])]:
    for lbl, mid, q in [
        ("Base-Qwen2.5-Coder-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", None),
        ("Vanilla-Qwen2.5-Coder-7B", "unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit", "bitsandbytes"),
        ("Vanilla-Llama-3.1-8B", "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", "bitsandbytes"),
    ]:
        JOBS.append((f"calib_{calib_tag}_spider1034_{lbl}.json", str(ood_paths["spider1034"]), ood_bundle, f"{lbl}-{calib_tag}", mid, None, q, extra_flags))
        JOBS.append((f"calib_{calib_tag}_bird_{lbl}.json", f"{orig_bundle}/eval_bird_minidev.jsonl", orig_bundle, f"{lbl}-{calib_tag}", mid, None, q, extra_flags))

# 3. Merged-LoRA zero-adapter-overhead latency audit on Run4-DrGRPO-Shaped-3B
if ADAPTERS["drgrpo"]:
    JOBS.append(("mergedlora_spider_Run4-DrGRPO-Shaped-3B.json", f"{orig_bundle}/eval_spider_dev.jsonl", orig_bundle, "Run4-DrGRPO-Merged16bit", "Qwen/Qwen2.5-Coder-3B-Instruct", ADAPTERS["drgrpo"], None, ["--merge-lora"]))

def _worker(gpu_id: int, subset: list):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_id)}
    for fname, sp, bd, lbl, mid, adp, q, extra in subset:
        out_p = f"/kaggle/working/outputs/eval/{fname}"
        cmd = ["verisql", "eval", "--split", sp, "--bundle-dir", bd, "--backend", "vllm", "--model", mid, "--label", lbl, "--output", out_p] + extra
        if adp:
            cmd += ["--adapter", adp]
        if q:
            cmd += ["--quantization", q]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode == 0:
            m = json.loads(pathlib.Path(out_p).read_text())["metrics"]
            print(f"[GPU{gpu_id}] {fname}: EX={m['ex_at_1']*100:.2f}% | SetEX={m['bird_set_ex_at_1']*100:.2f}% | Lat={m['median_latency_ms']}ms | Tok={m['mean_output_tokens']}")
        else:
            print(f"[GPU{gpu_id} FAILED] {fname}:\\n{proc.stderr[-900:]}")

with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    f0 = pool.submit(_worker, 0, [j for i, j in enumerate(JOBS) if i % 2 == 0])
    f1 = pool.submit(_worker, 1, [j for i, j in enumerate(JOBS) if i % 2 == 1])
    f0.result()
    f1.result()
"""
    _write_wave(
        "wave12b_spider_ood_and_calibration",
        "verisql-wave12b-spider-ood-calib",
        "petronumee",
        [
            _md_cell("# VeriSQL Wave 12b: Unfiltered Spider-1034 + Spider-DK/Syn/Realistic + Prompt/Token/Merged-LoRA Calibration"),
            _code_cell(INSTALL_CELL),
            _code_cell(CLONE_CELL),
            _code_cell(wave12b_eval),
        ],
        ["shahriarahmedseam/verisql-sqlite-bundle", "shahriarahmedseam/verisql-trained-adapters"],
    )

    # 9. Wave 13: SFT-Initialized DPO Control (Run 2b) + Qwen2.5-Coder-1.5B SFT Baseline (Run 10b)
    wave13_train = """
import concurrent.futures, os, subprocess, sys

def run_gpu0_sft1ep_then_dpo():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    with open("/kaggle/working/outputs/run_1b_sft_1ep_for_dpo.log", "w") as lf:
        subprocess.run(["verisql", "train", "--config", "configs/run_1b_sft_1ep.yaml", "--no-auto-resume"], env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)
    merge_py = (
        "from unsloth import FastLanguageModel; "
        "m, t = FastLanguageModel.from_pretrained('/kaggle/working/outputs/run_1b_sft_1ep/final_adapter', max_seq_length=3072, load_in_4bit=True); "
        "m.save_pretrained_merged('/tmp/sft_1ep_merged', t, save_method='merged_16bit')"
    )
    subprocess.run([sys.executable, "-c", merge_py], env=env, check=True)
    with open("/kaggle/working/outputs/run_2b_sft1ep_dpo.log", "w") as lf:
        subprocess.run(["verisql", "train", "--config", "configs/run_2b_sft1ep_dpo.yaml", "--no-auto-resume"], env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)

def run_gpu1_qwen1p5b_sft():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    with open("/kaggle/working/outputs/run_10b_qwen1p5b_sft.log", "w") as lf:
        subprocess.run(["verisql", "train", "--config", "configs/run_10b_qwen1p5b_sft.yaml", "--no-auto-resume"], env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)

with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    f0 = pool.submit(run_gpu0_sft1ep_then_dpo)
    f1 = pool.submit(run_gpu1_qwen1p5b_sft)
    f0.result()
    f1.result()
"""
    wave13_cells = _dual_train_and_eval_cells(
        "# VeriSQL Wave 13: SFT-Initialized DPO Control (Run 2b) + Qwen2.5-Coder-1.5B SFT Baseline (Run 10b)",
        "configs/run_2b_sft1ep_dpo.yaml",
        "configs/run_10b_qwen1p5b_sft.yaml",
        ["run_1b_sft_1ep", "run_2b_sft1ep_dpo", "run_10b_qwen1p5b_sft"],
        [
            ("Run2b-SFT1ep+DPO-3B", "/tmp/sft_1ep_merged", "/kaggle/working/outputs/run_2b_sft1ep_dpo/final_adapter"),
            ("Run10b-SFT-1.5B", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "/kaggle/working/outputs/run_10b_qwen1p5b_sft/final_adapter"),
        ],
    )
    wave13_cells[3] = _code_cell(wave13_train)
    _write_wave(
        "wave13_sft_dpo_and_1p5b_sft",
        "verisql-wave13-sft-dpo-and-1p5b-sft",
        "petronumee",
        wave13_cells,
        base_ds,
    )

    # 10. Wave 14: Llama-3.2-3B Dr.GRPO-Sparse (GPU 0) + Full BIRD-1534 Maj@8/pass@8 + External Published SQL-RL Anchors (GPU 1)
    wave14_body = """
import concurrent.futures, json, os, pathlib, shutil, subprocess, sys
sys.path.insert(0, "/tmp/GRPO-Reasoning/src")
from verisql.config import load_run_config
from verisql.data.build_bundle import build_full_bird_dev_eval

spider_bundle = str(load_run_config("configs/run_8b_llama32_drgrpo_sparse.yaml").data.resolve_bundle_dir())
bird1534_jsonl = str(build_full_bird_dev_eval("/tmp/bird_fulldev_cache", "/tmp/bird_fulldev_bundle"))
bird1534_bundle = "/tmp/bird_fulldev_bundle"

def find_adapter(key: str) -> str | None:
    for p in sorted(pathlib.Path("/kaggle/input").rglob("adapter_config.json")):
        if key in str(p.parent):
            return str(p.parent)
    return None

def run_gpu0_llama32_sparse():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    with open("/kaggle/working/outputs/run_8b_llama32_drgrpo_sparse.log", "w") as lf:
        subprocess.run(["verisql", "train", "--config", "configs/run_8b_llama32_drgrpo_sparse.yaml", "--no-auto-resume"], env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)
    out_root = pathlib.Path("/kaggle/working/outputs/run_8b_llama32_drgrpo_sparse")
    for ckpt in out_root.glob("checkpoint-*"):
        if (out_root / "final_adapter").exists():
            shutil.rmtree(ckpt, ignore_errors=True)
    shutil.rmtree(out_root / "final_adapter" / "ref", ignore_errors=True)
    adp = str(out_root / "final_adapter")
    for tag, sp, bd in [
        ("spider", f"{spider_bundle}/eval_spider_dev.jsonl", spider_bundle),
        ("bird", f"{spider_bundle}/eval_bird_minidev.jsonl", spider_bundle),
        ("bird1534", bird1534_jsonl, bird1534_bundle),
    ]:
        out_p = f"/kaggle/working/outputs/eval/{tag}_Run8b-Llama32-DrGRPO-Sparse-3B.json"
        cmd = ["verisql", "eval", "--split", sp, "--bundle-dir", bd, "--backend", "vllm", "--model", "unsloth/Llama-3.2-3B-Instruct", "--adapter", adp, "--label", "Run8b-Llama32-DrGRPO-Sparse-3B", "--output", out_p]
        subprocess.run(cmd, env=env, check=True)

def run_gpu1_maj8_and_external_sqlrl():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "1"}
    adp_sft = find_adapter("run_1_sft")
    adp_dr = find_adapter("run_4_drgrpo_shaped")
    jobs = [
        ("maj8_bird1534_Base-Qwen2.5-Coder-3B.json", bird1534_jsonl, bird1534_bundle, "Base-Qwen2.5-Coder-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", None, None, ["--k", "8"]),
        ("maj8_bird1534_Run1-SFT-3B.json", bird1534_jsonl, bird1534_bundle, "Run1-SFT-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", adp_sft, None, ["--k", "8"]),
        ("maj8_bird1534_Run4-DrGRPO-Shaped-3B.json", bird1534_jsonl, bird1534_bundle, "Run4-DrGRPO-Shaped-3B", "Qwen/Qwen2.5-Coder-3B-Instruct", adp_dr, None, ["--k", "8"]),
        ("spider_Arctic-Text2SQL-R1-7B.json", f"{spider_bundle}/eval_spider_dev.jsonl", spider_bundle, "Arctic-Text2SQL-R1-7B", "Snowflake/Arctic-Text2SQL-R1-7B", None, "bitsandbytes", ["--max-tokens", "1024"]),
        ("bird1534_Arctic-Text2SQL-R1-7B.json", bird1534_jsonl, bird1534_bundle, "Arctic-Text2SQL-R1-7B", "Snowflake/Arctic-Text2SQL-R1-7B", None, "bitsandbytes", ["--max-tokens", "1024"]),
        ("spider_Think2SQL-7B.json", f"{spider_bundle}/eval_spider_dev.jsonl", spider_bundle, "Think2SQL-7B", "simone-papicchio/Think2SQL-7B", None, "bitsandbytes", ["--max-tokens", "1024"]),
        ("bird1534_Think2SQL-7B.json", bird1534_jsonl, bird1534_bundle, "Think2SQL-7B", "simone-papicchio/Think2SQL-7B", None, "bitsandbytes", ["--max-tokens", "1024"]),
    ]
    for fname, sp, bd, lbl, mid, adp, q, extra in jobs:
        if lbl.startswith("Run") and not adp:
            continue
        out_p = f"/kaggle/working/outputs/eval/{fname}"
        cmd = ["verisql", "eval", "--split", sp, "--bundle-dir", bd, "--backend", "vllm", "--model", mid, "--label", lbl, "--output", out_p] + extra
        if adp:
            cmd += ["--adapter", adp]
        if q:
            cmd += ["--quantization", q]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode == 0:
            m = json.loads(pathlib.Path(out_p).read_text())["metrics"]
            print(f"[GPU1] {fname}: SetEX={m['bird_set_ex_at_1']*100:.2f}% | Maj@k={m.get('bird_set_maj_at_8', m.get('bird_set_maj_at_1', 0))*100:.2f}% | pass={m.get('bird_set_pass_at_k')}")
        else:
            print(f"[GPU1 FAILED] {fname}:\\n{proc.stderr[-800:]}")

with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    f0 = pool.submit(run_gpu0_llama32_sparse)
    f1 = pool.submit(run_gpu1_maj8_and_external_sqlrl)
    f0.result()
    f1.result()
"""
    _write_wave(
        "wave14_llama32_sparse_and_maj8_refs",
        "verisql-wave14-llama32-sparse-maj8",
        "petronumee",
        [
            _md_cell("# VeriSQL Wave 14: Llama-3.2-3B Dr.GRPO-Sparse + BIRD-1534 Maj@8/pass@8 + Published SQL-RL Anchors (Arctic-R1-7B & Think2SQL-7B)"),
            _code_cell(INSTALL_CELL),
            _code_cell(CLONE_CELL),
            _code_cell(wave14_body),
        ],
        ["shahriarahmedseam/verisql-sqlite-bundle", "shahriarahmedseam/verisql-trained-adapters"],
    )
    print("Generated all 10 Q1/TMLR Kaggle Dual-T4 wave directories successfully.")


if __name__ == "__main__":
    main()
