"""Master Statistical Verification Engine for VeriSQL-3B (Waves 1–16).

Computes across ALL harvested evaluation reports:
- 10,000-resample bootstrap 95% CIs on Spider-1034, Spider-1026, Spider-DK/Syn/Realistic,
  Full BIRD-Dev (1,534, w/ and w/o evidence), Full BIRD-500 (497), and BIRD-334.
- Exact index-aligned two-sided binomial McNemar tests + step-down Holm-Bonferroni (FWER)
  and Benjamini-Hochberg (FDR) multiple-testing adjustments across EVERY hypothesis family:
    1. Core Post-Training Paradigm Comparisons (Full BIRD-1534, Full BIRD-500, Spider-1034)
    2. De-Confounded Single-Factor Controls (Norm vs Shaping vs KL vs SFT Warmstart vs DPO)
    3. 3-Seed Stability Analysis (Run 4 Shaped vs Run 4b Sparse across Seeds {42, 101, 202})
    4. Step-Matched 600-Step Leave-One-Out Reward Component Ablations (AST Gate, R_sig, R_eff)
    5. Cross-Family (Llama-3.2-3B) and Cross-Scale (Qwen2.5-Coder-1.5B) Generalization
    6. Fair 7B/8B AWQ Baselines & Published 7B SQL-RL Reference Anchors
- Automated 9-category SQL failure-mode taxonomy + PaperBanana NeurIPS-2025 styled vector figure.
- Exports `docs/statistical_analysis.json` and `docs/full_experimental_ledger.md`.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from verisql.config import SandboxConfig
from verisql.verifier.sandbox import (
    SQLiteSandboxPool,
    compute_execution_set_hash,
    match_against_gold_bird_set,
)

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# Canonical alias mapping so minor label variations across waves resolve cleanly
LABEL_ALIASES: dict[str, str] = {
    "Run6-R1-SFT-DrGRPO-3B": "Run6-R1-SFT+DrGRPO-3B",
    "Run6-SFT+DrGRPO-3B": "Run6-R1-SFT+DrGRPO-3B",
    "Run6b-SFT1ep-DrGRPO-3B": "Run6b-SFT1ep+DrGRPO-3B",
    "Run2b-SFT1ep+DPO-3B": "Run2b-SFT1ep-DPO-3B",
    "Run8b-Llama32-DrGRPO-Sparse-3B": "Run8b-Llama3.2-DrGRPO-Sparse-3B",
}


def canonical_label(label: str) -> str:
    return LABEL_ALIASES.get(label, label)


def load_all_splits() -> dict[str, dict[str, dict[str, Any]]]:
    """Load every evaluation JSON across all harvested `outputs/wave*_results` folders."""
    splits: dict[str, dict[str, dict[str, Any]]] = {
        "spider1034": {},
        "spider": {},
        "spider_dk": {},
        "spider_syn": {},
        "spider_realistic": {},
        "bird1534": {},
        "noevid_bird1534": {},
        "bird500": {},
        "bird": {},
        "spider_pass8": {},
        "bird500_pass8": {},
        "bird1534_pass8": {},
        "calib": {},
        "mergedlora": {},
    }

    # Process in deterministic wave order so newer re-runs (e.g. Wave 15a AWQ over Wave 4 BnB)
    # are stored cleanly while preserving Wave 4 BnB under a tagged key if needed.
    wave_dirs = sorted(
        (p for p in (REPO_ROOT / "outputs").glob("wave*_results") if p.is_dir()),
        key=lambda p: (
            int("".join(ch for ch in p.name.split("_")[0] if ch.isdigit()) or 0),
            p.name,
        ),
    )

    for wd in wave_dirs:
        for jf in sorted(wd.rglob("*.json")):
            if "eval" not in str(jf.parent):
                continue
            name = jf.name
            if any(skip in name for skip in ("manifest", "trainer_state", "config")):
                continue
            try:
                rep = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "metrics" not in rep or "samples" not in rep:
                continue

            lbl = canonical_label(rep.get("label", jf.stem))
            rep["label"] = lbl
            rep["_source_file"] = str(jf.relative_to(REPO_ROOT))
            rep["_wave"] = wd.name

            # Tag legacy Wave 4 bitsandbytes 7B/8B separately if AWQ Wave 15a supersedes them
            if wd.name == "wave4_results" and ("7B" in lbl or "8B" in lbl):
                bnb_lbl = f"{lbl}-BnB4bit"
                if name.startswith("spider_"):
                    splits["spider"][bnb_lbl] = rep
                    if lbl not in splits["spider"]:
                        splits["spider"][lbl] = rep
                elif name.startswith("bird_"):
                    splits["bird"][bnb_lbl] = rep
                    if lbl not in splits["bird"]:
                        splits["bird"][lbl] = rep
                continue

            if name.startswith("calib_"):
                splits["calib"][jf.stem] = rep
            elif name.startswith("mergedlora_"):
                splits["mergedlora"][jf.stem] = rep
            elif "pass8" in name or "maj8" in name:
                if "bird1534" in name:
                    splits["bird1534_pass8"][lbl] = rep
                elif "bird500" in name:
                    splits["bird500_pass8"][lbl] = rep
                elif "spider" in name:
                    splits["spider_pass8"][lbl] = rep
            elif name.startswith("noevid_bird1534_"):
                clean_lbl = lbl.removesuffix("-NoEvidence")
                splits["noevid_bird1534"][clean_lbl] = rep
            elif name.startswith("bird1534_"):
                splits["bird1534"][lbl] = rep
            elif name.startswith("bird500_"):
                splits["bird500"][lbl] = rep
            elif name.startswith("bird_"):
                splits["bird"][lbl] = rep
            elif name.startswith("spider1034_"):
                splits["spider1034"][lbl] = rep
            elif name.startswith("spider_dk_"):
                splits["spider_dk"][lbl] = rep
            elif name.startswith("spider_syn_"):
                splits["spider_syn"][lbl] = rep
            elif name.startswith("spider_realistic_"):
                splits["spider_realistic"][lbl] = rep
            elif name.startswith("spider_"):
                splits["spider"][lbl] = rep

    return splits


def enrich_bird_set_scores(
    bird_reports: dict[str, dict[str, Any]],
    eval_jsonl: Path,
    bundle_dir: Path,
) -> None:
    """Populate `bird_set_ex1` (official BIRD duplicate-collapsed set equivalence) if missing."""
    if not bird_reports or not eval_jsonl.exists():
        return
    needs_enrich = [
        rep for rep in bird_reports.values() if rep["samples"] and "bird_set_ex1" not in rep["samples"][0]
    ]
    if not needs_enrich:
        return

    rows = [json.loads(line) for line in eval_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    cfg = SandboxConfig(max_workers=4, max_vm_steps=20_000_000, timeout_seconds=10.0)
    pool = SQLiteSandboxPool(cfg)
    try:
        gold_tasks = [(bundle_dir / r["db_rel_path"], r["gold_sql"]) for r in rows]
        gold_execs = pool.execute_batch(gold_tasks)
        gold_set_hashes = [compute_execution_set_hash(g, float_tol=cfg.float_tol) for g in gold_execs]

        for rep in needs_enrich:
            samples = rep["samples"]
            if len(samples) != len(rows):
                continue
            pred_tasks = [
                (bundle_dir / rows[i]["db_rel_path"], (s.get("pred_sql") or "").strip())
                for i, s in enumerate(samples)
            ]
            pred_execs = pool.execute_batch(pred_tasks)
            set_hits = 0
            by_diff_hits: dict[str, list[int]] = {}
            for idx, (s, p_res) in enumerate(zip(samples, pred_execs, strict=True)):
                has_sql = bool((s.get("pred_sql") or "").strip())
                ok = has_sql and match_against_gold_bird_set(p_res, gold_set_hashes[idx], float_tol=cfg.float_tol)
                s["bird_set_ex1"] = bool(ok)
                s["row_idx"] = idx
                set_hits += int(ok)
                by_diff_hits.setdefault(s.get("difficulty", "moderate"), []).append(int(ok))
            rep["metrics"]["bird_set_ex_at_1"] = round(set_hits / max(len(samples), 1), 4)
            for diff, vals in by_diff_hits.items():
                if diff in rep.get("by_difficulty", {}):
                    rep["by_difficulty"][diff]["bird_set_ex_at_1"] = round(sum(vals) / len(vals), 4)
    finally:
        pool.close()


def bootstrap_ci(binary: np.ndarray, n_boot: int = 10_000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(binary)
    mean = float(binary.mean())
    idx = rng.integers(0, n, size=(n_boot, n))
    means = binary[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean, float(lo), float(hi)


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    total = 0.0
    log_denom = n * math.log(2.0)
    for i in range(k + 1):
        log_comb = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        total += math.exp(log_comb - log_denom)
    return min(1.0, 2.0 * total)


def apply_multiple_testing_corrections(rows: list[dict[str, Any]]) -> None:
    """Add exact step-down Holm-Bonferroni (`holm_p`) and Benjamini-Hochberg (`bh_fdr_p`) adjusted p-values."""
    m = len(rows)
    if m == 0:
        return
    order = sorted(range(m), key=lambda i: rows[i]["mcnemar_p"])

    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, rows[idx]["mcnemar_p"] * (m - rank))
        running_max = max(running_max, adj)
        rows[idx]["holm_p"] = running_max

    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        adj = min(1.0, rows[idx]["mcnemar_p"] * m / (rank + 1))
        running_min = min(running_min, adj)
        rows[idx]["bh_fdr_p"] = running_min


def paired_comparison(
    dataset: dict[str, dict[str, Any]],
    model_a: str,
    model_b: str,
    metric_key: str = "ex1",
) -> dict[str, Any] | None:
    """Index-aligned paired McNemar comparison immune to duplicate question_ids."""
    if model_a not in dataset or model_b not in dataset:
        return None
    samples_a = dataset[model_a]["samples"]
    samples_b = dataset[model_b]["samples"]

    if len(samples_a) == len(samples_b):
        pairs = [
            (bool(sa.get(metric_key, sa["ex1"])), bool(sb.get(metric_key, sb["ex1"])))
            for sa, sb in zip(samples_a, samples_b, strict=True)
        ]
    else:
        map_a = {(s.get("row_idx", i), s["id"]): bool(s.get(metric_key, s["ex1"])) for i, s in enumerate(samples_a)}
        map_b = {(s.get("row_idx", i), s["id"]): bool(s.get(metric_key, s["ex1"])) for i, s in enumerate(samples_b)}
        common = sorted(set(map_a) & set(map_b))
        if not common:
            return None
        pairs = [(map_a[k], map_b[k]) for k in common]

    n = len(pairs)
    a_wins = sum(1 for a_ok, b_ok in pairs if a_ok and not b_ok)
    b_wins = sum(1 for a_ok, b_ok in pairs if b_ok and not a_ok)
    both_ok = sum(1 for a_ok, b_ok in pairs if a_ok and b_ok)
    both_fail = sum(1 for a_ok, b_ok in pairs if not a_ok and not b_ok)
    p_val = exact_mcnemar_two_sided(a_wins, b_wins)
    acc_a = (both_ok + a_wins) / n
    acc_b = (both_ok + b_wins) / n
    return {
        "model_a": model_a,
        "model_b": model_b,
        "metric": metric_key,
        "n": n,
        "acc_a": round(acc_a * 100.0, 2),
        "acc_b": round(acc_b * 100.0, 2),
        "delta_pp": round((acc_a - acc_b) * 100.0, 2),
        "a_only_wins": a_wins,
        "b_only_wins": b_wins,
        "both_correct": both_ok,
        "both_wrong": both_fail,
        "mcnemar_p": p_val,
    }


def classify_error(sample: dict[str, Any], metric_key: str = "ex1") -> str:
    if sample.get(metric_key, sample["ex1"]):
        return "Exact Match"
    sql = (sample.get("pred_sql") or "").strip()
    err = (sample.get("error") or "").lower()
    gold = (sample.get("gold_sql") or "").upper()
    pred_u = sql.upper()

    if not sql:
        return "Empty / Format Failure"
    if not sample["exec_ok"]:
        if "timeout" in err or "vmopcodelimit" in err or "interrupted" in err:
            return "Timeout / VM Limit"
        if "no such table" in err or "no such column" in err or "ambiguous column" in err:
            return "Schema Hallucination"
        if "syntax error" in err or "incomplete input" in err or "near" in err:
            return "SQL Syntax Error"
        return "Other Runtime Error"

    if ("DISTINCT" in gold and "DISTINCT" not in pred_u) or ("DISTINCT" in pred_u and "DISTINCT" not in gold):
        return "Semantic: DISTINCT / Multiplicity"
    if ("ORDER BY" in gold and "ORDER BY" not in pred_u) or (
        ("DESC" in gold and "ASC" in pred_u and "DESC" not in pred_u)
        or ("ASC" in gold and "DESC" in pred_u and "ASC" not in pred_u)
    ):
        return "Semantic: Ordering / Ranking"
    if ("JOIN" in gold and "JOIN" not in pred_u) or (gold.count("JOIN") != pred_u.count("JOIN")):
        return "Semantic: Join / Table Scope"
    return "Semantic: Filter / Projection / Agg"


def compute_multiseed_stats(splits: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """Compute exact 3-seed mean ± std for Dr.GRPO-Shaped (Run 4) and Dr.GRPO-Sparse (Run 4b)."""
    groups = {
        "DrGRPO-Shaped-3B (3 seeds)": [
            "Run4-DrGRPO-Shaped-3B",
            "Run4-DrGRPO-Shaped-3B-s101",
            "Run4-DrGRPO-Shaped-3B-s202",
        ],
        "DrGRPO-Sparse-3B (3 seeds)": [
            "Run4b-DrGRPO-Sparse-3B",
            "Run4b-DrGRPO-Sparse-3B-s101",
            "Run4b-DrGRPO-Sparse-3B-s202",
        ],
    }
    summary: dict[str, Any] = {}
    for gname, members in groups.items():
        summary[gname] = {}
        for skey, mkey in [
            ("spider", "ex_at_1"),
            ("bird", "bird_set_ex_at_1"),
            ("bird1534", "bird_set_ex_at_1"),
        ]:
            ds = splits.get(skey, {})
            vals = []
            per_seed = {}
            for m in members:
                if m in ds:
                    val = float(ds[m]["metrics"].get(mkey, ds[m]["metrics"]["ex_at_1"])) * 100.0
                    vals.append(val)
                    per_seed[m] = round(val, 2)
            if vals:
                arr = np.array(vals)
                summary[gname][skey] = {
                    "n_seeds": len(vals),
                    "mean_pct": round(float(arr.mean()), 2),
                    "std_ddof1_pct": round(float(arr.std(ddof=1)), 2) if len(vals) > 1 else 0.0,
                    "min_pct": round(float(arr.min()), 2),
                    "max_pct": round(float(arr.max()), 2),
                    "per_seed": per_seed,
                }
    return summary


def plot_error_taxonomy_neurips(
    taxonomy: dict[str, dict[str, dict[str, float]]],
    spider_n: int,
    bird_n: int,
) -> None:
    """PaperBanana NeurIPS 2025 styled 9-category outcome & failure decomposition."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#475569",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#0f172a",
            "text.color": "#0f172a",
            "xtick.color": "#334155",
            "ytick.color": "#1e293b",
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    models = [
        ("Base-Qwen2.5-Coder-3B", "Base 3B"),
        ("Run2-DPO-3B", "DPO 3B (No SFT)"),
        ("Run2b-SFT1ep-DPO-3B", "SFT(1ep)+DPO 3B"),
        ("Run5-DAPO-HighKL-3B", "DAPO High-KL (β=0.04)"),
        ("Run5b-DAPO-LowKL-3B", "DAPO Low-KL (β=0.001)"),
        ("Run4b-DrGRPO-Sparse-3B", "Dr.GRPO-Sparse"),
        ("Run3-GRPO-Sparse-3B", "GRPO-Sparse"),
        ("Run3b-GRPO-Shaped-3B", "GRPO-Shaped"),
        ("Run4-DrGRPO-Shaped-3B", "Dr.GRPO-Shaped"),
        ("Run1b-SFT-1ep-3B", "SFT 3B (1-ep)"),
        ("Run1-SFT-3B", "SFT 3B (2-ep)"),
        ("Run6-R1-SFT+DrGRPO-3B", "SFT(2ep)+Dr.GRPO"),
        ("Run6b-SFT1ep+DrGRPO-3B", "SFT(1ep)+Dr.GRPO"),
        ("Vanilla-Llama-3.1-8B", "Llama-3.1-8B"),
        ("Vanilla-Qwen2.5-7B", "Qwen2.5-7B"),
        ("Vanilla-Qwen2.5-Coder-7B", "Qwen2.5-Coder-7B"),
        ("Arctic-Text2SQL-R1-7B", "Arctic-SQL-R1-7B"),
        ("Think2SQL-7B", "Think2SQL-7B"),
    ]
    # Muted, colorblind-conscious NeurIPS 2025 pastel/academic palette + subtle hatch for schema hallucination
    cats = [
        ("Exact Match", "#2a9d8f", None),
        ("Semantic: Filter / Projection / Agg", "#5b8fd9", None),
        ("Semantic: Join / Table Scope", "#7c72c8", None),
        ("Semantic: DISTINCT / Multiplicity", "#b589d6", None),
        ("Semantic: Ordering / Ranking", "#e9c46a", None),
        ("Schema Hallucination", "#e76f51", "//"),
        ("SQL Syntax Error", "#d64550", None),
        ("Empty / Format Failure", "#7f1d1d", ".."),
        ("Other Runtime Error", "#c97b9b", None),
        ("Timeout / VM Limit", "#94a3b8", None),
    ]

    # Pick models present in BOTH splits (or primary bird split)
    present = [(k, lbl) for k, lbl in models if k in taxonomy["spider"] and k in taxonomy["bird_set"]]
    if not present:
        return

    fig_h = max(5.6, 0.44 * len(present) + 1.8)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, fig_h), dpi=240)
    for ax, split_key, title in [
        (ax1, "spider", f"In-Domain Spider-Dev (n = {spider_n:,})"),
        (ax2, "bird_set", f"Zero-Shot OOD BIRD-Dev (n = {bird_n:,}, Official Set EX)"),
    ]:
        y = np.arange(len(present))
        left = np.zeros(len(present))
        for cat_name, color, hatch in cats:
            vals = np.array([taxonomy[split_key][k].get(cat_name, 0.0) for k, _ in present])
            ax.barh(
                y,
                vals,
                left=left,
                color=color,
                edgecolor="#ffffff",
                linewidth=0.5,
                hatch=hatch,
                height=0.66,
                label=cat_name if ax is ax1 else None,
            )
            left += vals
        ax.set_yticks(y)
        ax.set_yticklabels(
            [lbl for _, lbl in present] if ax is ax1 else [""] * len(present),
            fontweight="bold",
            fontsize=9.2,
        )
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of Held-Out Queries (%)")
        ax.set_title(title, pad=10)
        ax.grid(axis="x", linestyle="--", color="#cbd5e1", alpha=0.6, zorder=0)
        ax.set_axisbelow(True)

    handles, labels = ax1.get_legend_handles_labels()
    leg = fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=5,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.995),
    )
    fig.tight_layout(rect=[0.0, 0.01, 1.0, 0.89])
    fig.savefig(
        FIG_DIR / "error_taxonomy.pdf",
        bbox_inches="tight",
        bbox_extra_artists=[leg],
        pad_inches=0.22,
        facecolor="#ffffff",
    )
    fig.savefig(
        FIG_DIR / "error_taxonomy.png",
        bbox_inches="tight",
        bbox_extra_artists=[leg],
        pad_inches=0.22,
        facecolor="#ffffff",
    )
    plt.close(fig)


def main() -> None:
    splits = load_all_splits()

    # Enrich legacy Wave 2-5 BIRD-334 JSONs locally with official BIRD Set EX@1 if missing
    if splits["bird"]:
        enrich_bird_set_scores(
            splits["bird"],
            eval_jsonl=REPO_ROOT / "data/bundle/eval_bird_minidev.jsonl",
            bundle_dir=REPO_ROOT / "data/bundle",
        )

    # Merge Spider-1034 and Spider-1026 views (keep both!)
    spider_primary = splits["spider1034"] if len(splits["spider1034"]) >= 6 else splits["spider"]
    bird_primary = splits["bird1534"] if len(splits["bird1534"]) >= 6 else (splits["bird500"] or splits["bird"])

    # Compute 95% Bootstrap CIs across EVERY split
    ci_summary: dict[str, dict[str, Any]] = {}
    split_metric_specs = [
        ("spider1034", splits["spider1034"], "ex1"),
        ("spider1026", splits["spider"], "ex1"),
        ("spider_dk", splits["spider_dk"], "ex1"),
        ("spider_syn", splits["spider_syn"], "ex1"),
        ("spider_realistic", splits["spider_realistic"], "ex1"),
        ("bird1534_set", splits["bird1534"], "bird_set_ex1"),
        ("bird1534_multiset", splits["bird1534"], "ex1"),
        ("noevid_bird1534_set", splits["noevid_bird1534"], "bird_set_ex1"),
        ("bird500_set", splits["bird500"], "bird_set_ex1"),
        ("bird334_set", splits["bird"], "bird_set_ex1"),
        ("bird334_multiset", splits["bird"], "ex1"),
    ]
    for out_key, ds, m_key in split_metric_specs:
        if not ds:
            continue
        ci_summary[out_key] = {}
        for label, rep in sorted(ds.items()):
            arr = np.array([1.0 if s.get(m_key, s["ex1"]) else 0.0 for s in rep["samples"]])
            mean, lo, hi = bootstrap_ci(arr)
            m = rep["metrics"]
            ci_summary[out_key][label] = {
                "n": len(arr),
                "hits": int(arr.sum()),
                "ex_at_1_pct": round(mean * 100, 2),
                "ci95_low_pct": round(lo * 100, 2),
                "ci95_high_pct": round(hi * 100, 2),
                "valid_sql_pct": round(float(m.get("valid_sql_rate", 0.0)) * 100, 2),
                "strict_fmt_pct": round(float(m.get("strict_format_rate", 0.0)) * 100, 2),
                "median_latency_ms": m.get("median_latency_ms"),
                "mean_output_tokens": m.get("mean_output_tokens"),
                "tokens_per_sec": m.get("tokens_per_sec"),
                "wave": rep.get("_wave"),
            }

    # Comprehensive Paired McNemar Hypothesis Families
    core_pairs = [
        ("Run5b-DAPO-LowKL-3B", "Base-Qwen2.5-Coder-3B"),
        ("Run5b-DAPO-LowKL-3B", "Run1-SFT-3B"),
        ("Run5b-DAPO-LowKL-3B", "Run2b-SFT1ep-DPO-3B"),
        ("Run5b-DAPO-LowKL-3B", "Run6b-SFT1ep+DrGRPO-3B"),
        ("Run5b-DAPO-LowKL-3B", "Vanilla-Llama-3.1-8B"),
        ("Run5b-DAPO-LowKL-3B", "Vanilla-Qwen2.5-7B"),
        ("Run5b-DAPO-LowKL-3B", "Vanilla-Qwen2.5-Coder-7B"),
        ("Run4-DrGRPO-Shaped-3B", "Base-Qwen2.5-Coder-3B"),
        ("Run4-DrGRPO-Shaped-3B", "Run1-SFT-3B"),
        ("Run3-GRPO-Sparse-3B", "Run1-SFT-3B"),
        ("Run4-DrGRPO-Shaped-3B", "Run2-DPO-3B"),
        ("Run4-DrGRPO-Shaped-3B", "Run3-GRPO-Sparse-3B"),
        ("Run4-DrGRPO-Shaped-3B", "Run5-DAPO-HighKL-3B"),
        ("Run6-R1-SFT+DrGRPO-3B", "Run1-SFT-3B"),
        ("Run6-R1-SFT+DrGRPO-3B", "Run4-DrGRPO-Shaped-3B"),
        ("Run4-DrGRPO-Shaped-3B", "Vanilla-Llama-3.1-8B"),
        ("Run4-DrGRPO-Shaped-3B", "Vanilla-Qwen2.5-7B"),
        ("Run4-DrGRPO-Shaped-3B", "Vanilla-Qwen2.5-Coder-7B"),
        ("Run1-SFT-3B", "Vanilla-Qwen2.5-7B"),
        ("Run1-SFT-3B", "Vanilla-Llama-3.1-8B"),
    ]
    deconfound_pairs = [
        ("Run4-DrGRPO-Shaped-3B", "Run3b-GRPO-Shaped-3B"),      # Pure Norm: Dr.GRPO vs GRPO (Shaped, β=0.001)
        ("Run4-DrGRPO-Shaped-3B", "Run4b-DrGRPO-Sparse-3B"),     # Pure Shaping: Shaped vs Sparse (Dr.GRPO, β=0.001)
        ("Run3b-GRPO-Shaped-3B", "Run3-GRPO-Sparse-3B"),         # Shaping+KL under GRPO
        ("Run4b-DrGRPO-Sparse-3B", "Run3-GRPO-Sparse-3B"),       # Norm+KL under Sparse
        ("Run5b-DAPO-LowKL-3B", "Run5-DAPO-HighKL-3B"),          # Pure KL: β=0.001 vs β=0.04 (DAPO Shaped)
        ("Run5b-DAPO-LowKL-3B", "Run4-DrGRPO-Shaped-3B"),        # Pure Clip: DAPO vs Dr.GRPO (Shaped, β=0.001)
        ("Run6b-SFT1ep+DrGRPO-3B", "Run1b-SFT-1ep-3B"),          # 1-ep SFT -> Dr.GRPO gain
        ("Run6b-SFT1ep+DrGRPO-3B", "Run1-SFT-3B"),               # 1-ep SFT+RL vs 2-ep SFT
        ("Run6b-SFT1ep+DrGRPO-3B", "Run4-DrGRPO-Shaped-3B"),     # 1-ep SFT+RL vs Pure RL
        ("Run2b-SFT1ep-DPO-3B", "Run2-DPO-3B"),                  # Warmstart SFT->DPO vs Cold DPO
        ("Run2b-SFT1ep-DPO-3B", "Run1b-SFT-1ep-3B"),             # SFT->DPO vs SFT-1ep
        ("Run4-600-DrGRPO-Shaped-3B", "Run9-DrGRPO-NoGate-3B"),  # Pure AST Gate (600 steps)
        ("Run4-600-DrGRPO-Shaped-3B", "Run9b-DrGRPO-NoSig-3B"),  # Pure R_sig (600 steps)
        ("Run4-600-DrGRPO-Shaped-3B", "Run9c-DrGRPO-NoEff-3B"),  # Pure R_eff (600 steps)
        ("Run4-DrGRPO-Shaped-3B", "Run9-DrGRPO-NoGate-3B"),
        ("Run4-DrGRPO-Shaped-3B", "Run9b-DrGRPO-NoSig-3B"),
        ("Run4-DrGRPO-Shaped-3B", "Run9c-DrGRPO-NoEff-3B"),
    ]
    cross_family_pairs = [
        ("Run8-Llama3.2-DrGRPO-3B", "Base-Llama-3.2-3B"),
        ("Run8b-Llama3.2-DrGRPO-Sparse-3B", "Base-Llama-3.2-3B"),
        ("Run8-Llama3.2-DrGRPO-3B", "Run7-Llama3.2-SFT-3B"),
        ("Run8b-Llama3.2-DrGRPO-Sparse-3B", "Run7-Llama3.2-SFT-3B"),
        ("Run8b-Llama3.2-DrGRPO-Sparse-3B", "Run8-Llama3.2-DrGRPO-3B"),
        ("Run10-DrGRPO-Shaped-1.5B", "Base-Qwen2.5-Coder-1.5B"),
        ("Run10-DrGRPO-Shaped-1.5B", "Run10b-SFT-1.5B"),
        ("Run10c-DrGRPO-Sparse-1.5B", "Run10b-SFT-1.5B"),
        ("Run10-DrGRPO-Shaped-1.5B", "Run10c-DrGRPO-Sparse-1.5B"),
    ]
    maj8_pairs = [
        ("Run5b-DAPO-LowKL-3B", "Base-Qwen2.5-Coder-3B"),
        ("Run5b-DAPO-LowKL-3B", "Base-Qwen2.5-Coder-3B-DirectSQL"),
        ("Run5b-DAPO-LowKL-3B", "Run1-SFT-3B"),
        ("Run5b-DAPO-LowKL-3B", "Run4-DrGRPO-Shaped-3B"),
        ("Run4-DrGRPO-Shaped-3B", "Base-Qwen2.5-Coder-3B"),
        ("Run4-DrGRPO-Shaped-3B", "Base-Qwen2.5-Coder-3B-DirectSQL"),
        ("Run4-DrGRPO-Shaped-3B", "Run1-SFT-3B"),
        ("Run1-SFT-3B", "Base-Qwen2.5-Coder-3B"),
        ("Base-Qwen2.5-Coder-3B-DirectSQL", "Base-Qwen2.5-Coder-3B"),
    ]

    mcnemar_families: dict[str, list[dict[str, Any]]] = {}
    for fam_name, ds, m_key, pairs in [
        ("core_spider1034", splits["spider1034"], "ex1", core_pairs),
        ("core_spider1026", splits["spider"], "ex1", core_pairs),
        ("core_bird1534_set", splits["bird1534"], "bird_set_ex1", core_pairs),
        ("core_bird1534_multiset", splits["bird1534"], "ex1", core_pairs),
        ("core_bird500_set", splits["bird500"], "bird_set_ex1", core_pairs),
        ("deconfound_spider1026", splits["spider"], "ex1", deconfound_pairs),
        ("deconfound_bird1534_set", splits["bird1534"], "bird_set_ex1", deconfound_pairs),
        ("cross_family_spider1026", splits["spider"], "ex1", cross_family_pairs),
        ("cross_family_bird1534_set", splits["bird1534"], "bird_set_ex1", cross_family_pairs),
        ("cross_family_bird334_set", splits["bird"], "bird_set_ex1", cross_family_pairs),
        ("bird1534_maj8_set", splits["bird1534_pass8"], "bird_set_maj_ok", maj8_pairs),
        ("bird1534_pass8_set", splits["bird1534_pass8"], "bird_set_exk", maj8_pairs),
    ]:
        rows: list[dict[str, Any]] = []
        for a, b in pairs:
            res = paired_comparison(ds, a, b, metric_key=m_key)
            if res is not None:
                rows.append(res)
        apply_multiple_testing_corrections(rows)
        if rows:
            mcnemar_families[fam_name] = rows

    # Error taxonomy on primary Spider + BIRD-1534 (merge Spider-1034 + Spider-1026 models for taxonomy)
    taxonomy: dict[str, dict[str, dict[str, float]]] = {"spider": {}, "bird_set": {}, "bird_multiset": {}}
    # Prefer spider1034 when available, otherwise spider1026
    spider_tax_src = {**splits["spider"], **splits["spider1034"]}
    for out_key, ds, m_key in [
        ("spider", spider_tax_src, "ex1"),
        ("bird_set", bird_primary, "bird_set_ex1"),
        ("bird_multiset", bird_primary, "ex1"),
    ]:
        for label, rep in sorted(ds.items()):
            counts = Counter(classify_error(s, metric_key=m_key) for s in rep["samples"])
            n = max(len(rep["samples"]), 1)
            taxonomy[out_key][label] = {k: round(v * 100.0 / n, 2) for k, v in counts.items()}

    spider_n = next((len(r["samples"]) for r in spider_primary.values()), 1026)
    bird_n = next((len(r["samples"]) for r in bird_primary.values()), 1534)
    plot_error_taxonomy_neurips(taxonomy, spider_n=spider_n, bird_n=bird_n)

    multiseed = compute_multiseed_stats(splits)

    # Extract pass@k & Maj@8 summary
    passk_summary: dict[str, dict[str, Any]] = {}
    for pk_split in ("spider_pass8", "bird500_pass8", "bird1534_pass8"):
        if not splits[pk_split]:
            continue
        passk_summary[pk_split] = {}
        for lbl, rep in sorted(splits[pk_split].items()):
            m = rep["metrics"]
            passk_summary[pk_split][lbl] = {
                "n": rep.get("num_examples"),
                "pass_at_k": {k: round(v * 100, 2) for k, v in m.get("pass_at_k", {}).items()},
                "bird_set_pass_at_k": {k: round(v * 100, 2) for k, v in m.get("bird_set_pass_at_k", {}).items()}
                if m.get("bird_set_pass_at_k")
                else None,
                "maj_at_8": round(m["maj_at_8"] * 100, 2) if m.get("maj_at_8") is not None else None,
                "bird_set_maj_at_8": round(m["bird_set_maj_at_8"] * 100, 2)
                if m.get("bird_set_maj_at_8") is not None
                else None,
            }

    # Calibration & merged-LoRA summary
    calib_summary = {
        k: {
            "label": rep["label"],
            "n": rep.get("num_examples"),
            "ex_at_1_pct": round(rep["metrics"]["ex_at_1"] * 100, 2),
            "bird_set_ex_pct": round(rep["metrics"].get("bird_set_ex_at_1", rep["metrics"]["ex_at_1"]) * 100, 2),
            "valid_sql_pct": round(rep["metrics"]["valid_sql_rate"] * 100, 2),
            "strict_fmt_pct": round(rep["metrics"]["strict_format_rate"] * 100, 2),
            "median_latency_ms": rep["metrics"].get("median_latency_ms"),
            "mean_output_tokens": rep["metrics"].get("mean_output_tokens"),
            "tokens_per_sec": rep["metrics"].get("tokens_per_sec"),
        }
        for k, rep in sorted({**splits["calib"], **splits["mergedlora"]}.items())
    }

    payload = {
        "denominators": {"spider_primary": spider_n, "bird_primary": bird_n},
        "bootstrap_ci95": ci_summary,
        "mcnemar_families": mcnemar_families,
        "multiseed_3seed": multiseed,
        "passk_and_maj8": passk_summary,
        "calibration_and_merged_lora": calib_summary,
        "error_taxonomy_pct": taxonomy,
    }
    out_json = REPO_ROOT / "docs" / "statistical_analysis.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Emit crisp human/paper-ready Markdown ledger for exact transcription verification
    md_lines = ["# VeriSQL-3B Verified Experimental Ledger (Auto-Generated from JSONs)\n"]
    for skey in ("bird1534_set", "noevid_bird1534_set", "bird500_set", "spider1034", "spider1026", "spider_dk", "spider_syn", "spider_realistic"):
        if skey not in ci_summary:
            continue
        md_lines.append(f"\n## {skey.upper()}")
        md_lines.append("| Model | n | EX@1 [95% CI] | Valid SQL | Fmt OK | Med Lat (ms) | Mean Tok |")
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for lbl, v in ci_summary[skey].items():
            md_lines.append(
                f"| `{lbl}` | {v['n']} | **{v['ex_at_1_pct']:.2f}%** [{v['ci95_low_pct']:.1f}, {v['ci95_high_pct']:.1f}] "
                f"| {v['valid_sql_pct']:.1f}% | {v['strict_fmt_pct']:.1f}% | {v['median_latency_ms']} | {v['mean_output_tokens']} |"
            )

    md_lines.append("\n## Paired Exact McNemar Tests (with Holm-Bonferroni & BH-FDR)")
    for fam, rows in mcnemar_families.items():
        md_lines.append(f"\n### {fam}")
        md_lines.append("| Model A | Model B | n | Δ (pp) | Wins A:B | Raw p | Holm p | BH-FDR p |")
        md_lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            md_lines.append(
                f"| `{r['model_a']}` | `{r['model_b']}` | {r['n']} | {r['delta_pp']:+.2f} "
                f"| {r['a_only_wins']}:{r['b_only_wins']} | {r['mcnemar_p']:.4g} | {r['holm_p']:.4g} | {r['bh_fdr_p']:.4g} |"
            )

    (REPO_ROOT / "docs" / "full_experimental_ledger.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"Exported complete statistical analysis to {out_json} and docs/full_experimental_ledger.md")
    for fam, rows in mcnemar_families.items():
        print(f"\n=== {fam.upper()} ===")
        for r in rows:
            sig = "***" if r["mcnemar_p"] < 0.001 else "**" if r["mcnemar_p"] < 0.01 else "*" if r["mcnemar_p"] < 0.05 else "ns"
            print(
                f"  {r['model_a']:28s} vs {r['model_b']:26s} | n={r['n']:4d} | "
                f"Δ={r['delta_pp']:+6.2f} pp ({r['a_only_wins']:3d}:{r['b_only_wins']:3d}) | "
                f"p={r['mcnemar_p']:.4g} ({sig}) | holm={r['holm_p']:.4g}"
            )


if __name__ == "__main__":
    main()
