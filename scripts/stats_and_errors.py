"""Rigorous statistical significance tests (paired bootstrap 95% CIs + exact McNemar p-values)
and automated SQL error taxonomy across all evaluated models on Spider-Dev and BIRD Mini-Dev.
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

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_reports() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    spider: dict[str, dict[str, Any]] = {}
    bird: dict[str, dict[str, Any]] = {}
    for d in [
        REPO_ROOT / "outputs/wave2_results/outputs/eval",
        REPO_ROOT / "outputs/wave3_results/outputs/eval",
        REPO_ROOT / "outputs/wave4_results/outputs/eval",
        REPO_ROOT / "outputs/wave5_results/outputs/eval",
    ]:
        if not d.exists():
            continue
        for jf in sorted(d.glob("*.json")):
            if jf.name.startswith("spider_"):
                r = json.loads(jf.read_text(encoding="utf-8"))
                spider[r["label"]] = r
            elif jf.name.startswith("bird_"):
                r = json.loads(jf.read_text(encoding="utf-8"))
                bird[r["label"]] = r
    return spider, bird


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
    # Sum C(n, i) / 2^n for i = 0..k using log-gamma stability
    total = 0.0
    log_denom = n * math.log(2.0)
    for i in range(k + 1):
        log_comb = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        total += math.exp(log_comb - log_denom)
    return min(1.0, 2.0 * total)


def paired_comparison(
    dataset: dict[str, dict[str, Any]],
    model_a: str,
    model_b: str,
) -> dict[str, Any] | None:
    if model_a not in dataset or model_b not in dataset:
        return None
    sa = {s["id"]: bool(s["ex1"]) for s in dataset[model_a]["samples"]}
    sb = {s["id"]: bool(s["ex1"]) for s in dataset[model_b]["samples"]}
    common = sorted(set(sa) & set(sb))
    a_wins = sum(1 for i in common if sa[i] and not sb[i])
    b_wins = sum(1 for i in common if sb[i] and not sa[i])
    both_ok = sum(1 for i in common if sa[i] and sb[i])
    both_fail = sum(1 for i in common if not sa[i] and not sb[i])
    p_val = exact_mcnemar_two_sided(a_wins, b_wins)
    acc_a = sum(sa[i] for i in common) / len(common)
    acc_b = sum(sb[i] for i in common) / len(common)
    return {
        "model_a": model_a,
        "model_b": model_b,
        "n": len(common),
        "acc_a": round(acc_a, 4),
        "acc_b": round(acc_b, 4),
        "delta_pp": round((acc_a - acc_b) * 100.0, 2),
        "a_only_wins": a_wins,
        "b_only_wins": b_wins,
        "both_correct": both_ok,
        "both_wrong": both_fail,
        "mcnemar_p": p_val,
    }


def classify_error(sample: dict[str, Any]) -> str:
    if sample["ex1"]:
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

    # Executed cleanly without runtime error, but result mismatched gold:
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


def plot_error_taxonomy(taxonomy: dict[str, dict[str, dict[str, float]]]) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#94a3b8",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#0f172a",
            "text.color": "#0f172a",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
        }
    )

    models = [
        ("Base-Qwen2.5-Coder-3B", "Base 3B"),
        ("Run2-DPO-3B", "DPO 3B"),
        ("Run5-DAPO-HighKL-3B", "DAPO High-KL 3B"),
        ("Run3-GRPO-Sparse-3B", "GRPO-Sparse 3B"),
        ("Run4-DrGRPO-Shaped-3B", "Dr.GRPO-Shaped 3B"),
        ("Run1-SFT-3B", "SFT 3B"),
        ("Run6-R1-SFT+DrGRPO-3B", "R1 SFT+Dr.GRPO 3B"),
        ("Vanilla-Llama-3.1-8B", "Llama-3.1 8B"),
        ("Vanilla-Qwen2.5-7B", "Qwen2.5 7B"),
    ]
    cats = [
        ("Exact Match", "#10b981"),
        ("Semantic: Filter / Projection / Agg", "#3b82f6"),
        ("Semantic: Join / Table Scope", "#6366f1"),
        ("Semantic: DISTINCT / Multiplicity", "#a855f7"),
        ("Semantic: Ordering / Ranking", "#eab308"),
        ("Schema Hallucination", "#f97316"),
        ("SQL Syntax Error", "#ef4444"),
        ("Empty / Format Failure", "#991b1b"),
        ("Other Runtime Error", "#ec4899"),
        ("Timeout / VM Limit", "#64748b"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=180)
    for ax, split_key, title in [
        (ax1, "spider", "Spider-Dev (1,026 Queries) — Outcome & Error Taxonomy"),
        (ax2, "bird", "BIRD Mini-Dev (334 OOD Queries) — Outcome & Error Taxonomy"),
    ]:
        present = [(k, lbl) for k, lbl in models if k in taxonomy[split_key]]
        y = np.arange(len(present))
        left = np.zeros(len(present))
        for cat_name, color in cats:
            vals = np.array([taxonomy[split_key][k].get(cat_name, 0.0) for k, _ in present])
            ax.barh(y, vals, left=left, color=color, height=0.64, label=cat_name if ax is ax1 else None)
            left += vals
        ax.set_yticks(y)
        ax.set_yticklabels([lbl for _, lbl in present] if ax is ax1 else [""] * len(present), fontweight="bold")
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of Held-Out Queries (%)")
        ax.set_title(title)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(
        "Execution Outcome & Failure Mode Decomposition Across Post-Training Recipes",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(FIG_DIR / "error_taxonomy.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    spider, bird = load_reports()

    # 1. Bootstrap 95% CIs per model
    ci_summary: dict[str, dict[str, Any]] = {"spider": {}, "bird": {}}
    for split_key, ds in [("spider", spider), ("bird", bird)]:
        for label, rep in sorted(ds.items()):
            arr = np.array([1.0 if s["ex1"] else 0.0 for s in rep["samples"]])
            mean, lo, hi = bootstrap_ci(arr)
            ci_summary[split_key][label] = {
                "n": len(arr),
                "ex_at_1_pct": round(mean * 100, 2),
                "ci95_low_pct": round(lo * 100, 2),
                "ci95_high_pct": round(hi * 100, 2),
            }

    # 2. Key paired McNemar tests
    key_pairs = [
        ("Run4-DrGRPO-Shaped-3B", "Base-Qwen2.5-Coder-3B"),
        ("Run4-DrGRPO-Shaped-3B", "Run3-GRPO-Sparse-3B"),
        ("Run4-DrGRPO-Shaped-3B", "Run5-DAPO-HighKL-3B"),
        ("Run4-DrGRPO-Shaped-3B", "Run2-DPO-3B"),
        ("Run4-DrGRPO-Shaped-3B", "Run1-SFT-3B"),
        ("Run4-DrGRPO-Shaped-3B", "Vanilla-Llama-3.1-8B"),
        ("Run1-SFT-3B", "Vanilla-Qwen2.5-7B"),
        ("Run1-SFT-3B", "Vanilla-Llama-3.1-8B"),
        ("Run6-R1-SFT+DrGRPO-3B", "Run1-SFT-3B"),
        ("Run6-R1-SFT+DrGRPO-3B", "Run4-DrGRPO-Shaped-3B"),
        ("Run6-R1-SFT+DrGRPO-3B", "Vanilla-Qwen2.5-7B"),
        ("Run6-R1-SFT+DrGRPO-3B", "Vanilla-Llama-3.1-8B"),
    ]
    mcnemar_results: dict[str, list[dict[str, Any]]] = {"spider": [], "bird": []}
    for split_key, ds in [("spider", spider), ("bird", bird)]:
        for a, b in key_pairs:
            res = paired_comparison(ds, a, b)
            if res is not None:
                mcnemar_results[split_key].append(res)

    # 3. Error taxonomy
    taxonomy: dict[str, dict[str, dict[str, float]]] = {"spider": {}, "bird": {}}
    for split_key, ds in [("spider", spider), ("bird", bird)]:
        for label, rep in sorted(ds.items()):
            counts = Counter(classify_error(s) for s in rep["samples"])
            n = max(len(rep["samples"]), 1)
            taxonomy[split_key][label] = {k: round(v * 100.0 / n, 2) for k, v in counts.items()}

    plot_error_taxonomy(taxonomy)

    payload = {
        "bootstrap_ci95": ci_summary,
        "mcnemar_tests": mcnemar_results,
        "error_taxonomy_pct": taxonomy,
    }
    out_json = REPO_ROOT / "docs" / "statistical_analysis.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== PAIRED McNEMAR SIGNIFICANCE TESTS ===")
    for split_key in ("spider", "bird"):
        print(f"\n--- {split_key.upper()} ---")
        for row in mcnemar_results[split_key]:
            sig = "***" if row["mcnemar_p"] < 0.001 else "**" if row["mcnemar_p"] < 0.01 else "*" if row["mcnemar_p"] < 0.05 else "ns"
            print(
                f"{row['model_a']:24s} vs {row['model_b']:24s} | "
                f"Δ={row['delta_pp']:+6.2f} pp (wins {row['a_only_wins']:3d}:{row['b_only_wins']:3d}) | "
                f"p={row['mcnemar_p']:.2e} ({sig})"
            )

    print("\n=== BOOTSTRAP 95% CIs (BIRD OOD) ===")
    for lbl, info in ci_summary["bird"].items():
        print(f"  {lbl:25s}: {info['ex_at_1_pct']:5.2f}% [{info['ci95_low_pct']:5.2f}%, {info['ci95_high_pct']:5.2f}%]")


if __name__ == "__main__":
    main()
