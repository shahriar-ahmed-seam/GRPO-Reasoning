"""Rigorous statistical significance tests (paired bootstrap 95% CIs, exact McNemar p-values,
Holm-Bonferroni & Benjamini-Hochberg corrections, official BIRD set vs. multiset scoring)
and automated 9-category SQL error taxonomy across all evaluated models.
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


def load_reports() -> dict[str, dict[str, dict[str, Any]]]:
    """Load all available evaluation JSONs across Waves 2-12."""
    splits: dict[str, dict[str, dict[str, Any]]] = {
        "spider": {},
        "bird": {},
        "bird500": {},
        "bird1534": {},
        "spider1034": {},
    }
    search_dirs = sorted((REPO_ROOT / "outputs").glob("wave*_results/outputs/eval*"))
    for d in search_dirs:
        if not d.is_dir():
            continue
        for jf in sorted(d.glob("*.json")):
            name = jf.name
            if "pass8" in name or "maj8" in name:
                continue
            r = json.loads(jf.read_text(encoding="utf-8"))
            lbl = r["label"]
            if name.startswith("spider1034_"):
                splits["spider1034"][lbl] = r
            elif name.startswith("spider_"):
                splits["spider"][lbl] = r
            elif name.startswith("bird1534_"):
                splits["bird1534"][lbl] = r
            elif name.startswith("bird500_"):
                splits["bird500"][lbl] = r
            elif name.startswith("bird_"):
                splits["bird"][lbl] = r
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
            pred_tasks = [(bundle_dir / rows[i]["db_rel_path"], (s.get("pred_sql") or "").strip()) for i, s in enumerate(samples)]
            pred_execs = pool.execute_batch(pred_tasks)
            set_hits = 0
            for idx, (s, p_res) in enumerate(zip(samples, pred_execs, strict=True)):
                has_sql = bool((s.get("pred_sql") or "").strip())
                ok = has_sql and match_against_gold_bird_set(p_res, gold_set_hashes[idx], float_tol=cfg.float_tol)
                s["bird_set_ex1"] = bool(ok)
                s["row_idx"] = idx
                set_hits += int(ok)
            rep["metrics"]["bird_set_ex_at_1"] = round(set_hits / max(len(samples), 1), 4)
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

    # Holm-Bonferroni step-down (controls family-wise error rate strongly)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, rows[idx]["mcnemar_p"] * (m - rank))
        running_max = max(running_max, adj)
        rows[idx]["holm_p"] = running_max

    # Benjamini-Hochberg step-up (controls false discovery rate)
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
    """Index-aligned paired comparison preventing duplicate-question_id overwriting."""
    if model_a not in dataset or model_b not in dataset:
        return None
    samples_a = dataset[model_a]["samples"]
    samples_b = dataset[model_b]["samples"]

    if len(samples_a) == len(samples_b) and [s["id"] for s in samples_a] == [s["id"] for s in samples_b]:
        pairs = [
            (bool(sa.get(metric_key, sa["ex1"])), bool(sb.get(metric_key, sb["ex1"])))
            for sa, sb in zip(samples_a, samples_b, strict=True)
        ]
    else:
        # Fallback composite key (row_idx, id) if sizes differ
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
        "acc_a": round(acc_a, 4),
        "acc_b": round(acc_b, 4),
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


def plot_error_taxonomy(
    taxonomy: dict[str, dict[str, dict[str, float]]],
    spider_n: int = 1026,
    bird_n: int = 334,
) -> None:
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
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
        }
    )

    models = [
        ("Base-Qwen2.5-Coder-3B", "Base 3B"),
        ("Run2-DPO-3B", "DPO 3B"),
        ("Run5-DAPO-HighKL-3B", "DAPO High-KL 3B"),
        ("Run5b-DAPO-LowKL-3B", "DAPO Low-KL 3B"),
        ("Run4b-DrGRPO-Sparse-3B", "Dr.GRPO-Sparse 3B"),
        ("Run3-GRPO-Sparse-3B", "GRPO-Sparse 3B"),
        ("Run3b-GRPO-Shaped-3B", "GRPO-Shaped 3B"),
        ("Run4-DrGRPO-Shaped-3B", "Dr.GRPO-Shaped 3B"),
        ("Run1-SFT-3B", "SFT 3B (2-ep)"),
        ("Run6-R1-SFT+DrGRPO-3B", "SFT(2-ep)+Dr.GRPO"),
        ("Run6b-SFT1ep+DrGRPO-3B", "SFT(1-ep)+Dr.GRPO"),
        ("Vanilla-Llama-3.1-8B", "Llama-3.1 8B"),
        ("Vanilla-Qwen2.5-7B", "Qwen2.5 7B"),
        ("Vanilla-Qwen2.5-Coder-7B", "Qwen2.5-Coder 7B"),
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 6.2), dpi=220)
    for ax, split_key, title in [
        (ax1, "spider", f"In-Domain Spider-Dev (n = {spider_n:,})"),
        (ax2, "bird_set", f"Zero-Shot OOD BIRD (n = {bird_n:,}, Official Set EX)"),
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
        ax.set_title(title, pad=10)

    handles, labels = ax1.get_legend_handles_labels()
    # Legend cleanly placed ABOVE subplots so it never collides with x-axis labels
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=5,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=8.8,
        bbox_to_anchor=(0.5, 0.93),
    )
    fig.suptitle(
        "Execution Outcome & Failure Mode Decomposition Across Post-Training Paradigms",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0.01, 1, 0.83])
    fig.savefig(FIG_DIR / "error_taxonomy.pdf", bbox_inches="tight", facecolor="#ffffff")
    fig.savefig(FIG_DIR / "error_taxonomy.png", bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    splits = load_reports()
    spider = splits["spider1034"] if splits["spider1034"] else splits["spider"]
    bird_primary = splits["bird1534"] if splits["bird1534"] else (splits["bird500"] if splits["bird500"] else splits["bird"])

    # Enrich saved Wave 2-5 BIRD JSONs locally with official BIRD set-based equivalence
    if splits["bird"]:
        enrich_bird_set_scores(
            splits["bird"],
            eval_jsonl=REPO_ROOT / "data/bundle/eval_bird_minidev.jsonl",
            bundle_dir=REPO_ROOT / "data/bundle",
        )

    ci_summary: dict[str, dict[str, Any]] = {"spider": {}, "bird_set": {}, "bird_multiset": {}}
    for out_key, ds, m_key in [
        ("spider", spider, "ex1"),
        ("bird_set", bird_primary, "bird_set_ex1"),
        ("bird_multiset", bird_primary, "ex1"),
    ]:
        for label, rep in sorted(ds.items()):
            arr = np.array([1.0 if s.get(m_key, s["ex1"]) else 0.0 for s in rep["samples"]])
            mean, lo, hi = bootstrap_ci(arr)
            ci_summary[out_key][label] = {
                "n": len(arr),
                "hits": int(arr.sum()),
                "ex_at_1_pct": round(mean * 100, 2),
                "ci95_low_pct": round(lo * 100, 2),
                "ci95_high_pct": round(hi * 100, 2),
            }

    # Complete, transparent pairwise comparison suite (including null comparisons — zero cherry-picking)
    key_pairs = [
        ("Run4-DrGRPO-Shaped-3B", "Base-Qwen2.5-Coder-3B"),
        ("Run4-DrGRPO-Shaped-3B", "Run1-SFT-3B"),
        ("Run4-DrGRPO-Shaped-3B", "Run2-DPO-3B"),
        ("Run4-DrGRPO-Shaped-3B", "Run3-GRPO-Sparse-3B"),
        ("Run4-DrGRPO-Shaped-3B", "Run3b-GRPO-Shaped-3B"),
        ("Run4-DrGRPO-Shaped-3B", "Run4b-DrGRPO-Sparse-3B"),
        ("Run4-DrGRPO-Shaped-3B", "Run5-DAPO-HighKL-3B"),
        ("Run4-DrGRPO-Shaped-3B", "Run5b-DAPO-LowKL-3B"),
        ("Run5b-DAPO-LowKL-3B", "Run5-DAPO-HighKL-3B"),
        ("Run4-DrGRPO-Shaped-3B", "Vanilla-Llama-3.1-8B"),
        ("Run1-SFT-3B", "Vanilla-Qwen2.5-7B"),
        ("Run1-SFT-3B", "Vanilla-Llama-3.1-8B"),
        ("Run6-R1-SFT+DrGRPO-3B", "Run1-SFT-3B"),
        ("Run6-R1-SFT+DrGRPO-3B", "Run4-DrGRPO-Shaped-3B"),
        ("Run6b-SFT1ep+DrGRPO-3B", "Run1-SFT-3B"),
        ("Run6b-SFT1ep+DrGRPO-3B", "Run4-DrGRPO-Shaped-3B"),
    ]
    mcnemar_results: dict[str, list[dict[str, Any]]] = {"spider": [], "bird_set": [], "bird_multiset": []}
    for out_key, ds, m_key in [
        ("spider", spider, "ex1"),
        ("bird_set", bird_primary, "bird_set_ex1"),
        ("bird_multiset", bird_primary, "ex1"),
    ]:
        for a, b in key_pairs:
            res = paired_comparison(ds, a, b, metric_key=m_key)
            if res is not None:
                mcnemar_results[out_key].append(res)
        apply_multiple_testing_corrections(mcnemar_results[out_key])

    # Cross-split family Holm-Bonferroni correction across the core 12 hypothesis family (Spider + BIRD Set)
    combined_core = [
        r
        for r in (mcnemar_results["spider"] + mcnemar_results["bird_set"])
        if not r["model_a"].startswith("Run6")
    ]
    apply_multiple_testing_corrections(combined_core)

    taxonomy: dict[str, dict[str, dict[str, float]]] = {"spider": {}, "bird_set": {}, "bird_multiset": {}}
    for out_key, ds, m_key in [
        ("spider", spider, "ex1"),
        ("bird_set", bird_primary, "bird_set_ex1"),
        ("bird_multiset", bird_primary, "ex1"),
    ]:
        for label, rep in sorted(ds.items()):
            counts = Counter(classify_error(s, metric_key=m_key) for s in rep["samples"])
            n = max(len(rep["samples"]), 1)
            taxonomy[out_key][label] = {k: round(v * 100.0 / n, 2) for k, v in counts.items()}

    spider_n = next((len(r["samples"]) for r in spider.values()), 1026)
    bird_n = next((len(r["samples"]) for r in bird_primary.values()), 334)
    plot_error_taxonomy(taxonomy, spider_n=spider_n, bird_n=bird_n)

    payload = {
        "denominators": {"spider": spider_n, "bird": bird_n},
        "bootstrap_ci95": ci_summary,
        "mcnemar_tests": mcnemar_results,
        "error_taxonomy_pct": taxonomy,
    }
    out_json = REPO_ROOT / "docs" / "statistical_analysis.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"=== PAIRED McNEMAR SIGNIFICANCE TESTS (Spider n={spider_n}, BIRD n={bird_n}) ===")
    for split_key in ("spider", "bird_set", "bird_multiset"):
        print(f"\n--- {split_key.upper()} ---")
        for row in mcnemar_results[split_key]:
            sig = "***" if row["mcnemar_p"] < 0.001 else "**" if row["mcnemar_p"] < 0.01 else "*" if row["mcnemar_p"] < 0.05 else "ns"
            print(
                f"{row['model_a']:24s} vs {row['model_b']:24s} | n={row['n']:4d} | "
                f"Δ={row['delta_pp']:+6.2f} pp (wins {row['a_only_wins']:3d}:{row['b_only_wins']:3d}) | "
                f"raw_p={row['mcnemar_p']:.4f} ({sig}) | holm_p={row.get('holm_p', 1.0):.4f}"
            )


if __name__ == "__main__":
    main()
