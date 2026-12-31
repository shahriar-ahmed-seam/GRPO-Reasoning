# VeriSQL-3B: Execution-Verified Text-to-SQL Reasoning via GRPO

Post-training **`Qwen/Qwen2.5-Coder-3B-Instruct`** with online deterministic SQLite execution rewards (**GRPO / Dr.GRPO / DAPO**), systematically ablating **SFT vs. Off-Policy DPO vs. Sparse GRPO vs. Shaped Dr.GRPO vs. High-KL DAPO**, and shipping a **~1.9 GB `Q4_K_M` GGUF** specialist targeting higher multi-join execution accuracy (`EX@1`) than vanilla **7B–8B models**.

## Key Engineering Highlights
- **Deterministic Read-Only SQLite Sandbox (`src/verisql/verifier/sandbox.py`):** Opens databases via `mode=ro&immutable=1` URI and uses `conn.set_progress_handler()` with a **2M SQLite VM-opcode ceiling** + wall-clock deadline inside a `ProcessPoolExecutor`—eliminating Cartesian-join hangs without unsafe `SIGALRM` in CUDA/vLLM threads.
- **Anti-Reward-Hacking Hierarchical Rewards (`src/verisql/verifier/rewards.py`):** Uses `sqlglot` AST inspection (properly handling CTE aliases) to require **schema-grounded table references** before any execution/signature credit is awarded—blocking degenerate `SELECT 1;` reward hacking—plus a conditional efficiency bonus gated strictly on `exact_match == True`.
- **Zero-Variance Curriculum & On-Policy DPO Mining (`src/verisql/data/curate_splits.py`):** Filters out trivial `8/8` queries so GRPO updates carry non-zero group advantage variance from step 1, while harvesting execution-verified `(chosen, rejected)` pairs for DPO.
- **Fault-Tolerant 2-Hour HF Hub Checkpoint Sync (`src/verisql/training/callbacks.py`):** Automatically pushes resumable Trainer checkpoints every 110 minutes and stops gracefully at `11h 35m` before Kaggle's 12-hour cutoff, auto-resuming seamlessly on the next VM.
- **Dual-T4 Packing (`kaggle/launch_dual_t4.sh`):** Packs two 4-bit QLoRA + colocated vLLM 3B runs onto `cuda:0` and `cuda:1` of a single Kaggle 2×T4 session (up to **120 effective T4-GPU hours** across Friday pre-reset + Saturday/Sunday post-reset on one Kaggle account).

## Quickstart (Local Dev & Offline Smoke Test)

```bash
# 1. Install environment with uv
uv sync --extra dev

# 2. Run full unit test suite (sandbox timeout, SQL injection guard, anti-hacking rewards, HF resume)
uv run pytest

# 3. Build offline multi-table smoke bundle & verify 100% gold EX@1
uv run verisql prep --output-dir data/smoke_bundle --synthetic-smoke
uv run verisql eval \
  --split data/smoke_bundle/eval_spider_dev.jsonl \
  --bundle-dir data/smoke_bundle \
  --backend gold \
  --label Gold-Sanity \
  --output outputs/eval/gold_smoke.json
uv run verisql leaderboard outputs/eval/gold_smoke.json
```

## Full Weekend Pipeline (Spider + BIRD-SQL -> Kaggle 2×T4 -> GGUF -> Arena)

### 1. Build & Upload the Read-Only SQLite Bundle
```bash
uv run verisql prep \
  --output-dir data/bundle \
  --bird-train-json /path/to/bird/train/train.json \
  --bird-train-db-dir /path/to/bird/train/train_databases \
  --bird-minidev-json /path/to/bird/minidev/mini_dev_sqlite.json \
  --bird-minidev-db-dir /path/to/bird/minidev/dev_databases
```
Upload `data/bundle/` once as a Kaggle Dataset (`verisql-sqlite-bundle`) so every GPU worker mounts it read-only at `/kaggle/input/verisql-sqlite-bundle` with zero `/kaggle/working` disk overhead.

### 2. Run the 5-Worker Ablation Matrix on Kaggle 2×T4
Use `kaggle/verisql_worker.ipynb` (set Kaggle Secrets: `HF_TOKEN`, `WANDB_API_KEY`, `HF_CHECKPOINT_REPO`):
- **Wave 1 (2×T4 VM):** `configs/run_1_sft.yaml` (`cuda:0`) + `configs/run_2_dpo.yaml` (`cuda:1`)
- **Wave 2 (2×T4 VM):** `configs/run_3_grpo_sparse.yaml` (`cuda:0`) + `configs/run_4_drgrpo_shaped.yaml` (`cuda:1`)
- **Wave 3 (2×T4 VM):** `configs/run_5_dapo_highkl.yaml` (+ any resumed RL run)

### 3. Evaluate vs. Vanilla 8B Baselines & Export Quantized GGUF
```bash
# Evaluate winning adapter vs vanilla Llama-3.1-8B-Instruct & Qwen2.5-7B-Instruct
verisql eval --split data/bundle/eval_spider_dev.jsonl --backend vllm \
  --model Qwen/Qwen2.5-Coder-3B-Instruct --adapter outputs/run_4_drgrpo_shaped/final_adapter \
  --label VeriSQL-3B-DrGRPO --output outputs/eval/spider_drgrpo.json

verisql leaderboard outputs/eval/*.json --markdown-out outputs/eval/leaderboard.md

# Export Q4_K_M & Q8_0 GGUF + Ollama Modelfile
verisql export-gguf --adapter outputs/run_4_drgrpo_shaped/final_adapter \
  --output outputs/gguf --push-repo your-user/VeriSQL-3B-GGUF
```

### 4. Launch Local Tier 1 CLI Arena (Ollama) & Tier 2 HF Space
```bash
ollama create verisql-3b -f outputs/gguf/Modelfile
uv run verisql arena --specialist-model verisql-3b --rival-model llama-3.1-8b-instant
```
