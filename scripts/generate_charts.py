"""Generate publication-grade VeriSQL-3B ablation figures and mine qualitative win examples."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = [
    ("Base-Qwen2.5-Coder-3B", "Base 3B", "#64748b"),
    ("Run2-DPO-3B", "DPO 3B", "#94a3b8"),
    ("Run5-DAPO-HighKL-3B", "DAPO High-KL 3B", "#d97706"),
    ("Run3-GRPO-Sparse-3B", "GRPO-Sparse 3B", "#0284c7"),
    ("Run4-DrGRPO-Shaped-3B", "Dr.GRPO-Shaped 3B", "#059669"),
    ("Run1-SFT-3B", "SFT 3B", "#4f46e5"),
    ("Run6-R1-SFT+DrGRPO-3B", "R1 SFT+Dr.GRPO 3B", "#e11d48"),
    ("Vanilla-Llama-3.1-8B", "Llama-3.1 8B", "#dc2626"),
    ("Vanilla-Qwen2.5-7B", "Qwen2.5 7B", "#7c3aed"),
]


def _setup_style() -> None:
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
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.8,
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
        }
    )


def load_all_eval_reports() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    spider: dict[str, dict[str, Any]] = {}
    bird: dict[str, dict[str, Any]] = {}
    search_dirs = [
        REPO_ROOT / "outputs" / "wave2_results" / "outputs" / "eval",
        REPO_ROOT / "outputs" / "wave3_results" / "outputs" / "eval",
        REPO_ROOT / "outputs" / "wave4_results" / "outputs" / "eval",
        REPO_ROOT / "outputs" / "wave5_results" / "outputs" / "eval",
    ]
    for d in search_dirs:
        if not d.exists():
            continue
        for jf in sorted(d.glob("*.json")):
            if jf.name.startswith("spider_"):
                data = json.loads(jf.read_text(encoding="utf-8"))
                spider[data["label"]] = data
            elif jf.name.startswith("bird_"):
                data = json.loads(jf.read_text(encoding="utf-8"))
                bird[data["label"]] = data
    return spider, bird


def parse_rl_log(log_path: Path, fallback_kaggle_log: Path | None = None) -> list[dict[str, float]]:
    text = ""
    if log_path.exists():
        text = log_path.read_text(errors="ignore")
    elif fallback_kaggle_log and fallback_kaggle_log.exists():
        try:
            events = json.loads(fallback_kaggle_log.read_text(encoding="utf-8"))
            text = "".join(e.get("data", "") for e in events if e.get("stream_name") == "stdout")
        except Exception:
            text = fallback_kaggle_log.read_text(errors="ignore")
    if not text:
        return []
    rows: list[dict[str, float]] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("{'loss':") and "'reward':" in s:
            try:
                raw = ast.literal_eval(s)
                rows.append(
                    {
                        "reward": float(raw["reward"]),
                        "len": float(raw.get("completions/mean_length", 0.0)),
                        "kl": float(raw.get("kl", 0.0)),
                        "zero_std": float(raw.get("frac_reward_zero_std", 0.0)),
                    }
                )
            except Exception:
                pass
    return rows


def rolling_mean(vals: list[float], window: int = 25) -> np.ndarray:
    arr = np.asarray(vals, dtype=float)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


def plot_leaderboard_comparison(spider: dict[str, Any], bird: dict[str, Any]) -> None:
    present = [(k, lbl, col) for k, lbl, col in MODEL_ORDER if k in spider and k in bird]
    labels = [lbl for _, lbl, _ in present]
    sp_ex = [spider[k]["metrics"]["ex_at_1"] * 100 for k, _, _ in present]
    bd_ex = [bird[k]["metrics"]["ex_at_1"] * 100 for k, _, _ in present]
    colors = [col for _, _, col in present]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=180)
    y = np.arange(len(labels))

    b1 = ax1.barh(y, sp_ex, color=colors, height=0.62, edgecolor="#ffffff", linewidth=0.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontweight="bold")
    ax1.set_xlim(0, 86)
    ax1.set_xlabel("Execution Accuracy EX@1 (%)")
    ax1.set_title("Spider-Dev (1,026 Unseen Queries — In-Distribution)")
    ax1.grid(axis="x", alpha=0.6)
    ax1.set_axisbelow(True)
    for bar, val in zip(b1, sp_ex, strict=True):
        ax1.text(val + 1.1, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontweight="bold", fontsize=9.5)

    b2 = ax2.barh(y, bd_ex, color=colors, height=0.62, edgecolor="#ffffff", linewidth=0.8)
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(labels))
    ax2.set_xlim(0, 44)
    ax2.set_xlabel("Execution Accuracy EX@1 (%)")
    ax2.set_title("BIRD Mini-Dev (334 Real-World Schemas — Zero-Shot OOD)")
    ax2.grid(axis="x", alpha=0.6)
    ax2.set_axisbelow(True)
    for bar, val in zip(b2, bd_ex, strict=True):
        ax2.text(val + 0.6, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontweight="bold", fontsize=9.5)

    fig.suptitle(
        "VeriSQL-3B Ablation Showdown: SFT Memorizes In-Domain, Execution-Verified Dr.GRPO Generalizes OOD",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "leaderboard_spider_vs_bird.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_pareto_latency(spider: dict[str, Any], bird: dict[str, Any]) -> None:
    present = [(k, lbl, col) for k, lbl, col in MODEL_ORDER if k in spider and k in bird]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180)

    for ax, dataset, title, ypad in [
        (ax1, spider, "Spider-Dev: Accuracy vs. Median Latency", (43, 78)),
        (ax2, bird, "BIRD Mini-Dev (Zero-Shot OOD): Accuracy vs. Latency", (19, 37.5)),
    ]:
        ax.set_ylim(*ypad)
        for k, lbl, col in present:
            m = dataset[k]["metrics"]
            lat = max(m["median_latency_ms"], 1.0)
            ex = m["ex_at_1"] * 100
            is_rival = "7B" in k or "8B" in k
            marker = "D" if is_rival else "o"
            size = 135 if ("DrGRPO" in k or "R1" in k or "SFT" in k) else 95
            ax.scatter(lat, ex, s=size, color=col, marker=marker, edgecolors="#0f172a", linewidths=0.9, zorder=4)
            dx = 1.08 if lat < 2200 else 0.90
            dy = 0.6
            if "SFT" in k and dataset is spider:
                dy = -2.2
            elif "Sparse" in k:
                dy = -1.7 if dataset is spider else -1.1
            elif "DPO" in k:
                dy = -1.6 if dataset is spider else -0.6
            elif "Qwen2.5-7B" in k and dataset is bird:
                dy = -1.2
            elif "Base" in k and dataset is bird:
                dy = -1.3
            ax.annotate(
                f"{lbl}\n({ex:.1f}%, {lat:.0f}ms)",
                xy=(lat, ex),
                xytext=(lat * dx, ex + dy),
                fontsize=8.3,
                fontweight="bold" if ("DrGRPO" in k or "R1" in k or "SFT" in k) else "normal",
                color="#0f172a",
                ha="left" if lat < 2200 else "right",
            )
        ax.set_xscale("log")
        ax.set_xlabel("Median Inference Latency per Query (ms, log scale — lower is faster)")
        ax.set_ylabel("Execution Accuracy EX@1 (%)")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.45)

    fig.suptitle(
        "Accuracy–Latency Frontier: 3B Post-Trained Specialists Deliver 5–10× Speedup over 7B–8B Rivals",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "pareto_accuracy_vs_latency.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_rl_training_curves() -> None:
    runs = [
        ("Run4-DrGRPO-Shaped (β=0.001)", REPO_ROOT / "outputs/wave2_results/outputs/logs/run_4_drgrpo_shaped.log", None, "#059669"),
        ("Run3-GRPO-Sparse (β=0.004)", REPO_ROOT / "outputs/wave2_results/outputs/logs/run_3_grpo_sparse.log", None, "#0284c7"),
        (
            "Run5-DAPO-HighKL (β=0.04)",
            REPO_ROOT / "outputs/wave3_results/outputs/logs/run_5_dapo_highkl.log",
            REPO_ROOT / "outputs/wave3_results/verisql-wave3-dapo-highkl.log",
            "#d97706",
        ),
        (
            "Run6-R1 SFT→Dr.GRPO (β=0.004)",
            REPO_ROOT / "outputs/wave5_results/outputs/logs/run_6_r1_sft_drgrpo.log",
            REPO_ROOT / "outputs/wave5_results/verisql-wave5-r1-sft-drgrpo.log",
            "#e11d48",
        ),
    ]
    parsed = [(name, parse_rl_log(p, fb), col) for name, p, fb, col in runs]
    parsed = [(n, r, c) for n, r, c in parsed if r]
    if not parsed:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=180)
    w = 25

    for name, rows, col in parsed:
        rw = rolling_mean([r["reward"] for r in rows], w)
        ln = rolling_mean([r["len"] for r in rows], w)
        zs = rolling_mean([r["zero_std"] * 100 for r in rows], w)
        x = np.arange(len(rw)) + w

        axes[0].plot(x, rw, label=name, color=col, linewidth=2.1)
        axes[1].plot(x, ln, label=name, color=col, linewidth=2.1)
        axes[2].plot(x, zs, label=name, color=col, linewidth=2.1)

    axes[0].set_title("Online Execution Reward (25-Step MA)")
    axes[0].set_xlabel("RL Step")
    axes[0].set_ylabel("Mean Group Reward")
    axes[0].grid(True, alpha=0.5)

    axes[1].set_title("Reasoning Length Compression (No Bloat)")
    axes[1].set_xlabel("RL Step")
    axes[1].set_ylabel("Mean Completion Tokens")
    axes[1].grid(True, alpha=0.5)

    axes[2].set_title("Dead-Gradient Groups (Zero Reward Std)")
    axes[2].set_xlabel("RL Step")
    axes[2].set_ylabel("Zero-Variance Prompts (%)")
    axes[2].grid(True, alpha=0.5)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=len(parsed), frameon=False, bbox_to_anchor=(0.5, 0.94))
    fig.suptitle("Online GRPO / Dr.GRPO / DAPO Training Dynamics on Live SQLite Rollouts", fontsize=14, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(FIG_DIR / "rl_training_curves.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_difficulty_heatmap(spider: dict[str, Any], bird: dict[str, Any]) -> None:
    present = [(k, lbl) for k, lbl, _ in MODEL_ORDER if k in spider and k in bird]
    cols = [
        "Spider\nSimple",
        "Spider\nModerate",
        "Spider\nChallenging",
        "Spider\nMulti-Join",
        "BIRD OOD\nSimple",
        "BIRD OOD\nModerate",
        "BIRD OOD\nChallenging",
    ]
    matrix = np.zeros((len(present), len(cols)))
    for i, (k, _) in enumerate(present):
        s_bd = spider[k]["by_difficulty"]
        b_bd = bird[k]["by_difficulty"]
        matrix[i, 0] = s_bd.get("simple", {}).get("ex_at_1", 0) * 100
        matrix[i, 1] = s_bd.get("moderate", {}).get("ex_at_1", 0) * 100
        matrix[i, 2] = s_bd.get("challenging", {}).get("ex_at_1", 0) * 100
        matrix[i, 3] = (spider[k]["metrics"].get("multi_join_ex_at_1") or 0) * 100
        matrix[i, 4] = b_bd.get("simple", {}).get("ex_at_1", 0) * 100
        matrix[i, 5] = b_bd.get("moderate", {}).get("ex_at_1", 0) * 100
        matrix[i, 6] = b_bd.get("challenging", {}).get("ex_at_1", 0) * 100

    fig, ax = plt.subplots(figsize=(11.5, 5.6), dpi=180)
    im = ax.imshow(matrix, cmap="YlGnBu", aspect="auto", vmin=5, vmax=90)
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, fontweight="bold")
    ax.set_yticks(np.arange(len(present)))
    ax.set_yticklabels([lbl for _, lbl in present], fontweight="bold")

    for i in range(len(present)):
        for j in range(len(cols)):
            v = matrix[i, j]
            txt_color = "#0f172a" if v < 46 else "#f8fafc"
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", color=txt_color, fontweight="bold", fontsize=9.5)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Execution Accuracy EX@1 (%)")
    ax.set_title("Stratified SQL Complexity & Out-of-Distribution Generalization Matrix")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "difficulty_breakdown.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def mine_qualitative_wins(spider: dict[str, Any], bird: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Extract real benchmark cases where Dr.GRPO-Shaped-3B solves queries that Llama-3.1-8B and/or SFT fail."""
    out: dict[str, list[dict[str, Any]]] = {"spider_wins": [], "bird_ood_wins": []}
    bundle_dir = REPO_ROOT / "data" / "bundle"

    for split_key, dataset, split_file in [
        ("spider_wins", spider, bundle_dir / "eval_spider_dev.jsonl"),
        ("bird_ood_wins", bird, bundle_dir / "eval_bird_minidev.jsonl"),
    ]:
        if not split_file.exists():
            continue
        meta_by_id = {}
        for line in split_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                meta_by_id[r["id"]] = r

        needed = ["Run4-DrGRPO-Shaped-3B", "Run1-SFT-3B", "Base-Qwen2.5-Coder-3B", "Vanilla-Llama-3.1-8B"]
        if not all(m in dataset for m in needed):
            continue

        by_model = {m: {s["id"]: s for s in dataset[m]["samples"]} for m in needed}
        qwen7 = {s["id"]: s for s in dataset["Vanilla-Qwen2.5-7B"]["samples"]} if "Vanilla-Qwen2.5-7B" in dataset else {}

        candidates = []
        for ex_id, dr in by_model["Run4-DrGRPO-Shaped-3B"].items():
            ll = by_model["Vanilla-Llama-3.1-8B"].get(ex_id)
            sf = by_model["Run1-SFT-3B"].get(ex_id)
            bs = by_model["Base-Qwen2.5-Coder-3B"].get(ex_id)
            q7 = qwen7.get(ex_id)
            if not (dr["ex1"] and ll and not ll["ex1"] and bs and not bs["ex1"]):
                continue
            # Prioritize cases where Dr.GRPO ALSO beats SFT and/or Qwen-7B on moderate/challenging SQL
            score = (
                (3 if sf and not sf["ex1"] else 0)
                + (2 if q7 and not q7["ex1"] else 0)
                + (2 if dr["difficulty"] == "challenging" else 1 if dr["difficulty"] == "moderate" else 0)
                + min(dr.get("complexity_score", 0), 6) * 0.25
            )
            meta = meta_by_id.get(ex_id, {})
            candidates.append(
                (
                    score,
                    {
                        "id": ex_id,
                        "db_id": dr["db_id"],
                        "difficulty": dr["difficulty"],
                        "complexity_score": dr.get("complexity_score", 0),
                        "question": meta.get("question", ""),
                        "evidence": meta.get("evidence", ""),
                        "gold_sql": dr["gold_sql"],
                        "drgrpo_sql": dr["pred_sql"],
                        "sft_sql": sf["pred_sql"] if sf else "",
                        "sft_ex1": sf["ex1"] if sf else False,
                        "sft_err": sf["error"] if sf else "",
                        "base_sql": bs["pred_sql"],
                        "llama8b_sql": ll["pred_sql"],
                        "llama8b_err": ll["error"],
                        "qwen7b_sql": q7["pred_sql"] if q7 else "",
                        "qwen7b_ex1": q7["ex1"] if q7 else False,
                    },
                )
            )
        candidates.sort(key=lambda x: x[0], reverse=True)
        out[split_key] = [c[1] for c in candidates[:6]]

    (REPO_ROOT / "docs" / "qualitative_wins.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    _setup_style()
    spider, bird = load_all_eval_reports()
    print(f"Loaded {len(spider)} Spider reports, {len(bird)} BIRD reports.")
    plot_leaderboard_comparison(spider, bird)
    plot_pareto_latency(spider, bird)
    plot_rl_training_curves()
    plot_difficulty_heatmap(spider, bird)
    wins = mine_qualitative_wins(spider, bird)
    print(
        f"Generated 4 charts in {FIG_DIR} and mined "
        f"{len(wins['spider_wins'])} Spider wins + {len(wins['bird_ood_wins'])} BIRD OOD wins."
    )


if __name__ == "__main__":
    main()
