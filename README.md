# VeriSQL-3B: Execution-Verified Reinforcement Learning for Compact Text-to-SQL Reasoning

**Research Paper:** [VeriSQL_3B_Paper.pdf](paper/VeriSQL_3B_Paper.pdf) | **Full Statistical Ledger:** [docs/full_experimental_ledger.md](docs/full_experimental_ledger.md)

Post-training compact open-weight language models (**`Qwen2.5-Coder-3B-Instruct`**, **`Qwen2.5-Coder-1.5B-Instruct`**, and **`Llama-3.2-3B-Instruct`**) exclusively on clean **Spider-Train** schemas (zero BIRD training queries, zero synthetic LLM SQL) using deterministic live SQLite execution rewards (**GRPO / Dr.GRPO / DAPO**) across **27 post-training runs (~132 single-T4 GPU hours)** and **33 evaluated models** audited on unmodified **Spider-Dev (`n = 1,034`)**, **Spider-DK (`408`)**, **Spider-Syn (`1,034`)**, **Spider-Realistic (`508`)**, **Full BIRD-Dev (`n = 1,534`, with & without evidence)**, and **Full BIRD Mini-Dev (`n = 497`)**.

![VeriSQL-3B Execution-Verified RLVR Architecture](paper/figures/fig1_architecture_paperbanana.png)

---

## Five Headline Empirical Discoveries

1. **De-Confounded Asymmetric Clipping (`DAPO-LowKL`, $\beta=0.001, \epsilon_{\text{high}}=0.28$) Breaks 40% Zero-Shot Full BIRD-Dev at 3B Scale:**
   - Removing KL over-anchoring ($\beta: 0.04 \to 0.001$) lifts DAPO by **`+10.72 pp` on Spider** ($p_{\text{Holm}}=1.0\times 10^{-15}$) and **`+5.02 pp` on Full BIRD-Dev (`1,534`)** ($p_{\text{Holm}}=9.4\times 10^{-5}$), turning DAPO into our **#1 3B specialist**: **`40.74%` BIRD-1534 Official Set EX@1** (`+5.54 pp` over 2-ep SFT, $p_{\text{Holm}}=1.5\times 10^{-4}$), **`29.34%` without domain evidence** (`+4.63 pp` over SFT), **`54.45%` Spider-Syn** (beating SFT), and **`66.15%` Spider-Dev** (`148` BIRD tokens, lowest 3B schema hallucination at `24.2%`).
   - Surpasses untuned **`Vanilla-Llama-3.1-8B-AWQ`** (`36.18%` zero-tax `direct_sql` / `18.64%` `<think>`) and **`Vanilla-Qwen2.5-7B-AWQ`** (`40.09%` `direct_sql` / `39.63%` `<think>`) on Full BIRD-Dev (`1,534`).
2. **Strict Causal De-Confounding & 3-Seed Stability (`Seeds {42, 101, 202}`):**
   - Holding $\beta=0.001$ constant in a $2\times 2$ factorial shows advantage normalization (`Dr.GRPO` vs. `GRPO`) is statistically null (`-0.20 pp` BIRD-1534, $p=0.87$), whereas AST-grounded hierarchical reward shaping slashes dead-gradient groups ($\sigma_R < 10^{-5}$) across 3 seeds from **`36.1% ± 2.1%` → `22.9% ± 0.3%`** and shortens OOD traces by 15% (`172` vs. `203` tok).
   - Across 3 seeds on Full BIRD-1534: **`Dr.GRPO-Shaped` = `39.00% ± 0.41%`** vs. **`Dr.GRPO-Sparse` = `38.53% ± 0.62%`** vs. **`SFT` = `35.20%`** vs. **`Base` = `35.07%`** (every RL seed beats SFT by `+2.6` to `+4.0 pp`).
3. **SFT Entropy Collapse, Shift-Regime Crossover & OOD `pass@8`/`Maj@8` Implosion:**
   - Template SFT leads within Spider-schema lexical shifts (`Spider-DK/Realistic`), then stalls on cross-benchmark enterprise BIRD (`35.20%`) and **collapses token entropy $22\times$ (`0.882 → 0.040`)**, causing a catastrophic **`-14.3 pp` `pass@8` drop below Base** on Full BIRD-500 (`51.5% → 37.2%` vs. `54.7%` RL) and a **`-6.06 pp` drop on Full BIRD-1534 execution-guided `Maj@8`** (`47.20% → 41.13%`, $p=1.2\times 10^{-6}$).
   - Meanwhile, **`Run5b-DAPO-LowKL-3B`** surges to **`63.89%` `pass@8`** (`+13.30 pp` over SFT, $p_{\text{Holm}}=8.6\times 10^{-28}$; `+4.50 pp` over `Base direct_sql`, $p_{\text{Holm}}=6.4\times 10^{-6}$) and **`52.22%` `Maj@8`** (`+11.08 pp` over SFT, $p_{\text{Holm}}=3.4\times 10^{-19}$; `+3.13 pp` over `Base direct_sql` `49.09%`, $p_{\text{Holm}}=0.0068$) on Full BIRD-Dev (`1,534`) — **statistically beating untuned `Qwen2.5-Coder-7B` (`49.80%` greedy, $p=0.044$) while bare `Base direct_sql` plateaus!** (`Run4-DrGRPO-Shaped` reaches `50.85%` `Maj@8` / `61.28%` `pass@8`.)
   - Warm-start controls confirm `SFT(1-ep)→DPO` (`35.59%`) repairs cold DPO's collapse (`30.90%`) yet adds zero OOD gain over 1-ep SFT (`35.66%`), and `SFT(1-ep)→Dr.GRPO` (`36.64%`) still trails zero-SFT RL by `-4.11 pp` ($p_{\text{Holm}}=0.0069$).
4. **Base-Capability Threshold Across Scales (`1.5B→3B`) & Families (`Llama-3.2-3B`):**
   - On weaker $\sim 20\%$ BIRD bases (`Qwen2.5-Coder-1.5B` `22.23%`, `Llama-3.2-3B` `19.95%`), online RL still yields significant BIRD-1534 gains (`+3.19 pp` at 1.5B; `+3.59 pp` Shaped and **`+4.30 pp` Sparse [`24.25%`]** on `Llama-3.2-3B`, $p\le 9.2\times 10^{-6}$), Shaped beats Sparse across all 3 splits at 1.5B and by `+3.02 pp` on `Llama-3.2` Spider ($p_{\text{Holm}}=0.045$), and RL cuts `Llama-3.2` schema hallucination by `-6.8` to `-6.9 pp` vs. SFT (`27.8%–28.0%` vs. `34.8%`).
5. **Untrained CoT-Tax Prompt Calibration & Merged-LoRA Deployment:**
   - Direct-SQL calibration exposes a `-6.85 pp` (3B: `41.92%` vs. `35.07%`) to `-17.54 pp` (`Llama-3.1-8B`: `36.18%` vs. `18.64%`) untrained `<think>` greedy penalty, of which online RL recovers 83% (86% / `40.94%` merged) while unlocking superior test-time scaling (`52.22%` vs. `49.09%` `Maj@8`). Merging LoRA (`--merge-lora`) on a single Tesla T4 cuts `DAPO-LowKL` latency to **`184.2 ms`** (`680.7 tok/s`) on Spider-1034 and **`436.4 ms`** (`345.9 tok/s`, `40.94%` Set EX) on BIRD-1534 — **37% faster than dual-T4 FP16 `Think2SQL-7B` (`691 ms`)**, with `Q4_K_M` GGUF running locally in 1.8 GB.

---

## Main Multi-Benchmark Leaderboard (Unmodified Full Splits)

| Model / Variant | Spider-1034 | Spider-Real | Spider-DK | Spider-Syn | **BIRD-1534 SetEX** | BIRD MultiEX | BIRD NoEvid | T4 Lat (BIRD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Run5b-DAPO-LowKL-3B` (`Maj@8` Exec Vote, $T=0.7$)** | --- | --- | --- | --- | **52.22%** | **47.72%** | --- | *(8 samples)* |
| **`Run4-DrGRPO-Shaped-3B` (`Maj@8` Exec Vote, $T=0.7$)** | --- | --- | --- | --- | 50.85% | 46.41% | --- | *(8 samples)* |
| **`Run5b-DAPO-LowKL-3B` (Merged FP16, greedy)** | 66.34% | --- | --- | --- | **40.94%** | **36.96%** | --- | **436 ms** |
| **`Run5b-DAPO-LowKL-3B` ($\beta=0.001$, greedy LoRA)** | 66.15% | 61.02% | 55.15% | **54.45%** | **40.74%** | **36.90%** | **29.34%** | 699 ms |
| `Run3-GRPO-Sparse-3B` ($\beta=0.004$) | 61.99% | 55.12% | 52.70% | 51.26% | 39.83% | 35.79% | 27.97% | 764 ms |
| `Run3b-GRPO-Shaped-3B` ($\beta=0.001$) | 64.70% | --- | --- | --- | 39.44% | 35.46% | --- | 760 ms |
| `Run4-DrGRPO-Shaped-3B` (3-seed mean: `39.00±0.41%`) | 63.83% | 57.28% | 53.19% | 52.80% | 39.24% | 35.33% | 26.86% | 808 ms |
| `Run4b-DrGRPO-Sparse-3B` (3-seed mean: `38.53±0.62%`) | 60.74% | --- | --- | --- | 38.92% | 34.94% | --- | 784 ms |
| `Run6b-SFT(1ep)+DrGRPO-3B` | 70.41% | --- | --- | --- | 36.64% | 33.25% | --- | 547 ms |
| `Run5-DAPO-HighKL-3B` ($\beta=0.04$) | 55.71% | 50.59% | 46.81% | 44.78% | 35.72% | 31.81% | --- | 1,059 ms |
| `Run2b-SFT(1ep)+DPO-3B` | 69.92% | --- | --- | --- | 35.59% | 32.59% | --- | 513 ms |
| `Run1-SFT-3B` (2 ep.) | **71.76%** | **64.57%** | **59.07%** | 54.26% | 35.20% | 32.27% | 24.71% | 533 ms |
| `Base-Qwen2.5-Coder-3B` (`think` / `direct_sql`; `Maj@8`: `47.2%` / `49.1%`) | 53.87% / 67.89% | 46.46% | 45.59% | 42.75% | 35.07% / 41.92% | 31.03% | 23.92% | 756 / 242 ms |
| `Run2-DPO-3B` (Cold, no SFT) | 52.61% | 42.91% | 42.16% | 42.26% | 30.90% | 27.18% | --- | 1,085 ms |
| *`Vanilla-Llama-3.1-8B-AWQ` (`think` / `direct_sql`)* | *30.08% / 65.47%* | *23.43%* | *22.55%* | *24.27%* | *18.64% / 36.18%* | *17.01%* | *---* | *3,135 / 677 ms* |
| *`Vanilla-Qwen2.5-7B-AWQ` (`think` / `direct_sql`)* | *63.25% / 66.54%* | *61.22%* | *49.02%* | *52.22%* | *39.63% / 40.09%* | *35.85%* | *---* | *828 / 406 ms* |
| *`Vanilla-Qwen2.5-Coder-7B-AWQ` (`think` / `direct`)* | *75.15% / 76.40%* | *72.83%* | *65.69%* | *65.76%* | *49.80% / 50.07%* | *44.65%* | *35.07%* | *1,230 / 400 ms* |
| *`Think2SQL-7B` (In-domain BIRD-Train RL, FP16 TP=2)* | *76.40%* | *---* | *---* | *---* | *54.56%* | *50.72%* | *---* | *691 ms* |
| *`Arctic-Text2SQL-R1-7B` (OmniSQL-2.5M+BIRD, FP16 TP=2)* | *80.75%* | *---* | *---* | *---* | *58.21%* | *53.39%* | *---* | *1,132 ms* |

*All rows evaluated on unmodified `Spider-Dev` ($n=1{,}034$) and full `BIRD-Dev` ($n=1{,}534$).*

---

## Publication Figures (PaperBanana / NeurIPS-2025 Styled Vector PDFs)

![In-Domain vs Zero-Shot OOD Crossover](docs/figures/leaderboard_spider_vs_bird.png)

![Test-Time Reasoning Frontier (pass@k) and Shift-Regime Crossover](docs/figures/passk_and_ood_suite.png)

![Causal Factor Isolation and Cross-Family / Cross-Scale Generality](docs/figures/deconfounded_and_crossfamily.png)

![Online RL Training Dynamics](docs/figures/rl_training_curves.png)

![Accuracy vs Inference Latency Pareto Frontier](docs/figures/pareto_accuracy_vs_latency.png)

![9-Category Error Taxonomy](docs/figures/error_taxonomy.png)

![Stratified SQL Complexity Matrix](docs/figures/difficulty_breakdown.png)

---

## Repository Structure

```text
├── src/verisql/          # Core package: VM-opcode SQLite sandbox, sqlglot AST rewards,
│                         # GRPO/Dr.GRPO/DAPO/SFT/DPO trainers, unified vLLM evaluator, GGUF export
├── configs/              # All 27 reproducible YAML training configurations
├── tests/                # Unit tests for sandbox safety, AST gating, rewards, and resume logic
├── scripts/              # Statistical audit (McNemar/Holm/BH) and PaperBanana figure generation
├── demos/                # Tier 1 CLI Arena, Tier 2 HF Space, Tier 3 zero-backend WebGPU + sql.js demo
├── kaggle/               # Generic dual-T4 training, evaluation, and dataset bundle templates
├── docs/                 # Publication figures, statistical_analysis.json, and full_experimental_ledger.md
└── paper/                # TMLR LaTeX source (main.tex, references.bib, tmlr.sty) and preprint PDF
```

## Quickstart, Verification & Reproduction

```bash
# 1. Install dev environment & run unit tests + linter
uv sync --extra dev
uv run ruff check src tests scripts/
uv run pytest -q

# 2. Recompute complete McNemar + Holm-Bonferroni + 3-seed statistics & PaperBanana figures
uv run --with matplotlib --with scipy python scripts/stats_and_errors.py
uv run --with matplotlib --with scipy python scripts/generate_charts.py

# 3. Compile TMLR preprint PDF (requires tectonic)
cd paper && tectonic -X compile main.tex && mv main.pdf VeriSQL_3B_Paper.pdf

# 4. Tier 3 Zero-Backend Browser Demo (Live SQLite WASM + WebGPU + Ollama)
python3 -m http.server 8080 --directory demos/tier3_webgpu_browser

# 5. Tier 1 Local CLI Arena (VeriSQL-3B GGUF via Ollama vs 8B API)
ollama create verisql-3b -f outputs/gguf/Modelfile
uv run verisql arena --specialist-model verisql-3b --rival-model llama-3.1-8b-instant
```
