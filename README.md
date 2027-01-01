# VeriSQL-3B: Execution-Verified Text-to-SQL Reasoning via GRPO

Post-training **`Qwen/Qwen2.5-Coder-3B-Instruct`** (~1.9 GB `Q4_K_M` GGUF) with online deterministic SQLite execution rewards (**GRPO / Dr.GRPO / DAPO**), running a controlled **5-way ablation (SFT vs. Off-Policy DPO vs. Sparse GRPO vs. Shaped Dr.GRPO vs. High-KL DAPO)** plus a **DeepSeek-R1 Cold-Start (`SFT → Dr.GRPO`)** run across **1,360 held-out queries** (167 live SQLite databases), and benchmarking head-to-head against vanilla **`Qwen2.5-7B-Instruct`** and **`Llama-3.1-8B-Instruct`**.

![VeriSQL-3B Ablation Showdown: Spider-Dev vs BIRD Mini-Dev](docs/figures/leaderboard_spider_vs_bird.png)

---

## Key Empirical Findings ("SFT Memorizes, RL Generalizes")

1. **3B Specialists Crush Vanilla `Llama-3.1-8B` Everywhere (at 5–10× Lower Latency):**
   - **`Run4-DrGRPO-Shaped-3B`** beats `Vanilla-Llama-3.1-8B` by **+17.6 pts** on Spider-Dev (`64.4%` vs `46.8%`, `445 ms` vs `4,323 ms`) and **+8.3 pts** on 100% zero-shot OOD BIRD Mini-Dev (`29.0%` vs `20.7%`, `909 ms` vs `7,265 ms`).
   - **`Run1-SFT-3B`** beats **both** `Vanilla-Llama-3.1-8B` (**+25.3 pts**) and **`Vanilla-Qwen2.5-7B`** (**+6.5 pts**: `72.1%` vs `65.6%`) on Spider-Dev at **7× lower latency** (`274 ms` vs `1,976 ms`).
2. **"SFT Memorizes, RL Generalizes" — Proven on Live SQLite Schemas:**
   - On in-distribution **Spider-Dev**, `Run1-SFT-3B` memorizes Spider's clean schema style and reaches **72.1% EX@1**.
   - On unseen, noisy real-world enterprise schemas (**BIRD Mini-Dev**, zero BIRD training data), `Run1-SFT-3B` overfits and collapses to **24.6% overall / 8.2% Challenging** (worse than the untrained 3B base model's `11.0%` Challenging!).
   - **`Run4-DrGRPO-Shaped-3B`** generalizes cleanly out-of-distribution: **#1 among all 3B models on BIRD Mini-Dev (`29.0%` overall, `15.1%` Challenging — nearly 2× SFT and tying `Vanilla-Qwen2.5-7B`'s `15.1%`)**.
3. **Every RL Ablation Lever Validated Cleanly:**
   - **Schema-Grounded Reward Shaping > Sparse Binary Outcome:** `Run4-DrGRPO-Shaped` beat `Run3-GRPO-Sparse` on both Spider (**+2.3%**) and BIRD (**+1.2%**) by cutting dead zero-variance prompt groups from `43%` down to `29%`.
   - **Low KL ($\beta=0.001$) > High KL ($\beta=0.04$):** Over-anchoring KL in `Run5-DAPO-HighKL` pinned completions near the base model's ~280-token verbose prior and cost **-8.2 pts** on Spider (`56.2%` vs `64.4%`) and **-5.4 pts** on BIRD (`23.6%` vs `29.0%`).
   - **Online Execution RL > Offline DPO:** Static offline `Run2-DPO-3B` regressed below the base 3B model on both benchmarks (`53.1%` Spider / `21.9%` BIRD), demonstrating why live online database rollouts matter.

---

## Full Held-Out Leaderboards (Zero DB Overlap with Train)

### Spider-Dev (1,026 Unseen Queries — In-Distribution)
| Model / Run | EX@1 | Valid SQL | Multi-Join EX@1 | Challenging EX@1 | Format OK | Median Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Run1-SFT-3B`** | **72.1%** | 93.0% | 40.1% | **35.0%** | **100.0%** | **274 ms** |
| `Vanilla-Qwen2.5-7B` | 65.6% | 93.7% | 45.4% | 35.0% | 99.9% | 1,976 ms |
| **`Run4-DrGRPO-Shaped-3B`** | **64.4%** | 88.6% | 39.0% | 28.3% | 99.8% | 445 ms |
| **`Run3-GRPO-Sparse-3B`** | 62.1% | 87.5% | 39.0% | 26.7% | 99.9% | 429 ms |
| **`Run5-DAPO-HighKL-3B`** | 56.2% | 83.1% | 32.6% | 21.7% | 99.3% | 604 ms |
| `Base-Qwen2.5-Coder-3B` | 54.4% | 82.5% | 31.4% | 15.0% | 86.7% | 341 ms |
| **`Run2-DPO-3B`** | 53.1% | 82.1% | 33.1% | 21.7% | 98.6% | 588 ms |
| `Vanilla-Llama-3.1-8B` | 46.8% | 88.8% | 32.6% | 23.3% | 88.6% | 4,323 ms |

### BIRD Mini-Dev (334 Real-World Schemas — 100% Zero-Shot Out-of-Distribution)
| Model / Run | EX@1 | Valid SQL | Multi-Join EX@1 | Challenging EX@1 | Format OK | Median Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Vanilla-Qwen2.5-7B` | 33.8% | 72.5% | 28.3% | 15.1% | 98.8% | 3,360 ms |
| **`Run4-DrGRPO-Shaped-3B`** | **29.0%** | **60.5%** | 15.0% | **15.1%** | 96.4% | 909 ms |
| **`Run3-GRPO-Sparse-3B`** | 27.8% | 57.5% | 15.0% | 15.1% | 99.1% | 864 ms |
| **`Run1-SFT-3B`** | 24.6% | 59.9% | 9.2% | 8.2% | 97.9% | 636 ms |
| **`Run5-DAPO-HighKL-3B`** | 23.6% | 60.2% | 10.8% | 8.2% | 95.2% | 1,155 ms |
| `Base-Qwen2.5-Coder-3B` | 23.1% | 59.0% | 10.0% | 11.0% | 68.9% | 716 ms |
| **`Run2-DPO-3B`** | 21.9% | 53.6% | 17.5% | 16.4% | 94.3% | 1,150 ms |
| `Vanilla-Llama-3.1-8B` | 20.7% | 67.4% | 15.0% | 12.3% | 81.1% | 7,265 ms |

---

## Training Dynamics, Accuracy–Latency Frontier & Stratified Complexity

![Online RL Training Dynamics across Dr.GRPO-Shaped, GRPO-Sparse, and DAPO-HighKL](docs/figures/rl_training_curves.png)

![Accuracy vs Inference Latency Pareto Frontier](docs/figures/pareto_accuracy_vs_latency.png)

![Stratified SQL Complexity & Out-of-Distribution Generalization Matrix](docs/figures/difficulty_breakdown.png)

---

## Real Qualitative Case Studies (Verbatim Eval Outputs)

### Case 1 — Zero-Shot BIRD OOD (`superhero` | Moderate): *"Who is the dumbest superhero?"*
- **`Run4-DrGRPO-Shaped-3B` (EXACT MATCH ✅):**
  ```sql
  SELECT superhero_name FROM superhero
  WHERE id = (
    SELECT hero_id FROM hero_attribute
    WHERE attribute_id = (SELECT id FROM attribute WHERE attribute_name = 'Intelligence')
    ORDER BY attribute_value ASC LIMIT 1
  )
  ```
- **`Run1-SFT-3B` (SQLITE ERROR ❌):** Overfit to Spider's `INTERSECT` templates and hallucinated `hero_attribute.attribute_name`.
- **`Vanilla-Llama-3.1-8B` (WRONG ANSWER ❌):** Wrote a verbose CTE and flipped the sort order (`ORDER BY attribute_value DESC LIMIT 1`), returning the *smartest* superhero.

### Case 2 — Zero-Shot BIRD OOD (`toxicology` | Challenging): *"List the elements of all the triple bonds."*
- **`Run4-DrGRPO-Shaped-3B` (EXACT MATCH ✅):**
  ```sql
  SELECT DISTINCT T1.element FROM atom AS T1
  INNER JOIN connected AS T2 ON T1.atom_id = T2.atom_id
  WHERE T2.bond_id IN (SELECT bond_id FROM bond WHERE bond_type = '#')
  ```
- **`Run1-SFT-3B` & `Vanilla-Llama-3.1-8B` (WRONG ❌):** Both omitted `DISTINCT` on the outer projection, returning duplicated atom rows (`Llama-3.1-8B` also joined an unnecessary `molecule` table).

---

## Systems & Verifier Architecture
- **Deterministic Read-Only SQLite Sandbox (`src/verisql/verifier/sandbox.py`):** Opens immutable read-only SQLite URIs (`mode=ro&immutable=1`) inside a CUDA/vLLM-safe `ThreadPoolExecutor` (avoiding POSIX `fork` deadlocks) with `conn.set_progress_handler()` enforcing a deterministic **2M VM-opcode cap** + wall-clock deadline against runaway Cartesian joins.
- **Anti-Reward-Hacking Hierarchical Rewards (`src/verisql/verifier/rewards.py`):** Uses `sqlglot` AST inspection (properly handling CTE aliases) to require **schema-grounded table references** before granting execution or result-signature credit — completely blocking degenerate `SELECT 1;` hacks — plus an efficiency bonus gated strictly on `exact_match == True`.
- **Dual-T4 Packing & 2-Hour HF Hub Checkpoint Sync (`kaggle/launch_dual_t4.sh`, `src/verisql/training/callbacks.py`):** Runs two 4-bit QLoRA + colocated vLLM 3B RL workers concurrently on `cuda:0` and `cuda:1` of a single Kaggle 2×T4 VM with automatic 110-minute HF Hub sync and 11h35m graceful cutoff.

---

## Quickstart & Interactive Demos

```bash
# 1. Install dev environment & verify unit tests (sandbox, anti-hacking rewards, HF resume)
uv sync --extra dev
uv run pytest -v

# 2. Tier 3 Zero-Backend Browser Demo (Live SQLite WASM + WebGPU + Ollama)
python3 -m http.server 8080 --directory demos/tier3_webgpu_browser
# Open http://localhost:8080

# 3. Tier 1 Local CLI Arena (VeriSQL-3B GGUF via Ollama vs 8B API)
ollama create verisql-3b -f outputs/gguf/Modelfile
uv run verisql arena --specialist-model verisql-3b --rival-model llama-3.1-8b-instant

# 4. Tier 2 Gradio Side-by-Side Web App (HF Space ready)
uv run --extra demo python demos/tier2_hf_space/app.py

# 5. Regenerate all 4 portfolio figures from eval JSONs & training logs
uv run --with matplotlib python3 scripts/generate_charts.py
```

## Full Reproduction Pipeline
```bash
# Build Spider + BIRD Mini-Dev SQLite bundle (167 DBs, 6,975 train, 1,360 held-out eval)
uv run verisql prep --output-dir data/bundle --include-bird-minidev

# Upload bundle to Kaggle Datasets & run Ablation Waves 1-5
bash kaggle/upload_bundle.sh data/bundle verisql-sqlite-bundle
kaggle kernels push -p kaggle/wave1_sft_dpo         # Run 1 (SFT) + Run 2 (DPO)
kaggle kernels push -p kaggle/wave2_drgrpo_sparse   # Run 4 (Dr.GRPO-Shaped) + Run 3 (GRPO-Sparse)
kaggle kernels push -p kaggle/wave3_dapo_highkl     # Run 5 (DAPO-HighKL) + Vanilla 7B/8B Evals
kaggle kernels push -p kaggle/wave4_eval_and_gguf   # Full Baseline Showdown
kaggle kernels push -p kaggle/wave5_r1_sft_drgrpo   # Run 6 (DeepSeek-R1 Cold-Start SFT -> Dr.GRPO) + Q4_K_M GGUF
```
