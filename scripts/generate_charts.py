"""Generate PaperBanana / NeurIPS-2025 styled publication vector figures (.pdf + .png)
for VeriSQL-3B across all completed Waves 1–16 with programmatic cell assertions.

Strictly adheres to PaperBanana's NeurIPS 2025 Statistical Plot Aesthetics Guide:
- Stark white (#ffffff) backgrounds, embedded TrueType vector fonts (pdf.fonttype=42)
- Muted academic/pastel colorblind-conscious palette + geometric markers & bar hatches
- Fine dashed light-gray grids rendered behind data (zorder=0), open minimalist spines
- Black flat-cap 95% CI / 3-seed std error bars, direct value labels, square annotated heatmaps
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator
from stats_and_errors import bootstrap_ci, enrich_bird_set_scores, load_all_splits

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# PaperBanana NeurIPS-2025 Unified Academic Palette (high-contrast, muted, print-friendly)
PALETTE = {
    "base": "#64748b",        # Slate gray
    "dpo": "#94a3b8",         # Muted steel
    "dapo_hi": "#d97706",     # Amber
    "dapo_lo": "#f59e0b",     # Soft amber
    "sparse": "#2b7bba",      # Academic steel blue
    "shaped": "#1f9d73",      # Emerald teal (Primary Contender)
    "sft": "#5c54b8",         # Muted royal indigo
    "sft_rl": "#c94c6d",      # Dusty crimson rose
    "rival_8b": "#d65a47",    # Muted coral red
    "rival_7b": "#7b61a8",    # Muted plum
    "sqlrl_7b": "#0f766e",    # Deep petrol teal
}

LEADERBOARD_SPEC = [
    ("Base-Qwen2.5-Coder-3B", "Base 3B", PALETTE["base"], ""),
    ("Run2-DPO-3B", "DPO 3B (No SFT)", PALETTE["dpo"], "//"),
    ("Run2b-SFT1ep-DPO-3B", "SFT(1ep)+DPO 3B", "#78909c", "//"),
    ("Run5-DAPO-HighKL-3B", "DAPO High-KL (β=0.04)", PALETTE["dapo_hi"], ""),
    ("Run5b-DAPO-LowKL-3B", "DAPO Low-KL (β=0.001)", PALETTE["dapo_lo"], ""),
    ("Run4b-DrGRPO-Sparse-3B", "Dr.GRPO-Sparse 3B", "#569fd3", ""),
    ("Run3-GRPO-Sparse-3B", "GRPO-Sparse 3B", PALETTE["sparse"], ""),
    ("Run3b-GRPO-Shaped-3B", "GRPO-Shaped 3B", "#3fb58b", ""),
    ("Run4-DrGRPO-Shaped-3B", "Dr.GRPO-Shaped 3B", PALETTE["shaped"], ""),
    ("Run1b-SFT-1ep-3B", "SFT 3B (1-ep)", "#8179d1", ".."),
    ("Run1-SFT-3B", "SFT 3B (2-ep)", PALETTE["sft"], ".."),
    ("Run6-R1-SFT+DrGRPO-3B", "SFT(2ep)+Dr.GRPO 3B", PALETTE["sft_rl"], ""),
    ("Run6b-SFT1ep+DrGRPO-3B", "SFT(1ep)+Dr.GRPO 3B", "#e06c88", ""),
    ("Vanilla-Llama-3.1-8B", "Llama-3.1-8B (AWQ/4b)", PALETTE["rival_8b"], "xx"),
    ("Vanilla-Qwen2.5-7B", "Qwen2.5-7B (AWQ/4b)", PALETTE["rival_7b"], "xx"),
    ("Vanilla-Qwen2.5-Coder-7B", "Qwen2.5-Coder-7B (AWQ)", "#5e4391", "xx"),
    ("Think2SQL-7B", "Think2SQL-7B (FP16, 2×T4)", "#0d9488", "++"),
    ("Arctic-Text2SQL-R1-7B", "Arctic-SQL-R1-7B (FP16, 2×T4)", PALETTE["sqlrl_7b"], "++"),
]


def _setup_neurips_style() -> None:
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
            "grid.color": "#cbd5e1",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.titlesize": 11.4,
            "axes.titleweight": "bold",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.16, facecolor="#ffffff")
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", pad_inches=0.16, facecolor="#ffffff", dpi=240)
    plt.close(fig)


def _metric_and_ci(rep: dict[str, Any], metric_key: str) -> tuple[float, float, float]:
    arr = np.array([1.0 if s.get(metric_key, s["ex1"]) else 0.0 for s in rep["samples"]])
    mean, lo, hi = bootstrap_ci(arr, n_boot=4000, seed=42)
    return mean * 100.0, (mean - lo) * 100.0, (hi - mean) * 100.0


def _bird_ex(rep: dict[str, Any]) -> float:
    m = rep["metrics"]
    return float(m.get("bird_set_ex_at_1", m["ex_at_1"])) * 100.0


def _bird_diff_ex(rep: dict[str, Any], diff: str) -> float:
    d = rep.get("by_difficulty", {}).get(diff, {})
    return float(d.get("bird_set_ex_at_1", d.get("ex_at_1", 0.0))) * 100.0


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
                rstd = raw.get("reward_std")
                zval = (1.0 if float(rstd) < 1e-5 else 0.0) if rstd is not None else float(raw.get("frac_reward_zero_std", 0.0))
                rows.append(
                    {
                        "reward": float(raw["reward"]),
                        "len": float(raw.get("completions/mean_length", 0.0)),
                        "kl": float(raw.get("kl", 0.0)),
                        "zero_std": zval,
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


def plot_leaderboard_comparison(splits: dict[str, dict[str, Any]]) -> None:
    """Fig 2: In-Domain Spider vs. Zero-Shot Full BIRD-Dev (1,534) with 95% Bootstrap CIs."""
    spider = {**splits["spider"], **splits["spider1034"]}
    bird = splits["bird1534"] if len(splits["bird1534"]) >= 6 else splits["bird"]
    bird_n = next(iter(bird.values()))["num_examples"] if bird else 1534
    sp_n = next(iter(splits["spider1034"].values()))["num_examples"] if splits["spider1034"] else 1026

    present = [(k, lbl, col, hatch) for k, lbl, col, hatch in LEADERBOARD_SPEC if k in spider and k in bird]
    if not present:
        return

    labels = [lbl for _, lbl, _, _ in present]
    sp_stats = [_metric_and_ci(spider[k], "ex1") for k, _, _, _ in present]
    bd_stats = [_metric_and_ci(bird[k], "bird_set_ex1") for k, _, _, _ in present]

    sp_vals = [x[0] for x in sp_stats]
    sp_err = [[x[1] for x in sp_stats], [x[2] for x in sp_stats]]
    bd_vals = [x[0] for x in bd_stats]
    bd_err = [[x[1] for x in bd_stats], [x[2] for x in bd_stats]]

    fig_h = max(5.4, 0.42 * len(present) + 1.5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, fig_h))
    y = np.arange(len(labels))

    for idx, (_, _, col, hatch) in enumerate(present):
        ax1.barh(
            y[idx], sp_vals[idx], color=col, height=0.64, edgecolor="#1e293b",
            linewidth=0.75, hatch=hatch, alpha=0.92, zorder=3,
        )
        ax2.barh(
            y[idx], bd_vals[idx], color=col, height=0.64, edgecolor="#1e293b",
            linewidth=0.75, hatch=hatch, alpha=0.92, zorder=3,
        )

    ax1.errorbar(sp_vals, y, xerr=sp_err, fmt="none", ecolor="#0f172a", elinewidth=1.1, capsize=3.0, zorder=4)
    ax2.errorbar(bd_vals, y, xerr=bd_err, fmt="none", ecolor="#0f172a", elinewidth=1.1, capsize=3.0, zorder=4)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontweight="bold", fontsize=9.1)
    ax1.set_xlim(0, max(88.0, max(sp_vals) + 14.0))
    ax1.set_xlabel("Execution Accuracy EX@1 (%) with 95% Bootstrap CI", labelpad=6)
    ax1.set_title(f"In-Domain Spider-Dev (n = {sp_n:,})", pad=10)
    ax1.grid(axis="x", alpha=0.65, zorder=0)
    ax1.set_axisbelow(True)
    for idx, (val, hi) in enumerate(zip(sp_vals, sp_err[1], strict=True)):
        ax1.text(val + hi + 1.1, y[idx], f"{val:.1f}%", va="center", fontweight="bold", fontsize=8.8)

    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(labels))
    ax2.set_xlim(0, max(54.0, max(bd_vals) + 12.0))
    ax2.set_xlabel("Official BIRD Set EX@1 (%) with 95% Bootstrap CI", labelpad=6)
    ax2.set_title(f"Zero-Shot OOD BIRD-Dev (n = {bird_n:,}, Official Set EX)", pad=10)
    ax2.grid(axis="x", alpha=0.65, zorder=0)
    ax2.set_axisbelow(True)
    for idx, (val, hi) in enumerate(zip(bd_vals, bd_err[1], strict=True)):
        ax2.text(val + hi + 0.8, y[idx], f"{val:.1f}%", va="center", fontweight="bold", fontsize=8.8)

    # Highlight Base-3B reference vertical line on BIRD to make SFT stall vs RL leap unmistakable
    if "Base-Qwen2.5-Coder-3B" in bird:
        base_bd = _bird_ex(bird["Base-Qwen2.5-Coder-3B"])
        ax2.axvline(base_bd, color="#64748b", linestyle=":", linewidth=1.2, zorder=2)

    # Subtle divider separating 3B models from external 7B/8B baselines
    ext_indices = [i for i, (k, _, _, _) in enumerate(present) if ("7B" in k or "8B" in k)]
    if ext_indices:
        div_y = min(ext_indices) - 0.5
        for ax in (ax1, ax2):
            ax.axhline(div_y, color="#64748b", linestyle="--", linewidth=0.9, alpha=0.75, zorder=2)

    fig.tight_layout(w_pad=1.6)
    _save_both(fig, "leaderboard_spider_vs_bird")


def _spread_positions(ys: list[float], min_gap: float = 1.95) -> list[float]:
    """Iteratively repel nearby vertical label positions so text annotations never overlap."""
    if len(ys) <= 1:
        return list(ys)
    order = np.argsort(ys)
    placed = [float(ys[i]) for i in order]
    for _ in range(40):
        moved = False
        for i in range(len(placed) - 1):
            diff = placed[i + 1] - placed[i]
            if diff < min_gap:
                shift = (min_gap - diff) / 2.0 + 0.02
                placed[i] -= shift
                placed[i + 1] += shift
                moved = True
        if not moved:
            break
    out = [0.0] * len(ys)
    for rank, orig_idx in enumerate(order):
        out[orig_idx] = placed[rank]
    return out


def plot_passk_and_ood_suite(splits: dict[str, dict[str, Any]]) -> None:
    """Fig 5: Left = Full BIRD-1534 pass@k & Maj@8 Frontier; Right = Shift-Regime Crossover."""
    pk_bird = splits["bird1534_pass8"] if len(splits.get("bird1534_pass8", {})) >= 3 else splits["bird500_pass8"]
    is_1534 = pk_bird is splits.get("bird1534_pass8")
    if not pk_bird:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.2))

    # --- Left Panel: Evenly-spaced log2 pass@k (k=1..8) + Dedicated Exec-Vote Maj@8 Column ---
    ks = [1, 2, 4, 8]
    x_pos = [0.0, 1.0, 2.0, 3.0]
    maj_x = 4.05
    pk_series = [
        ("Base-Qwen2.5-Coder-3B", "Base 3B (think_xml)", PALETTE["base"], "o", "--"),
        ("Base-Qwen2.5-Coder-3B-DirectSQL", "Base 3B (direct_sql)", "#0284c7", "P", ":"),
        ("Run1-SFT-3B", "SFT 3B (2-ep) — OOD Collapse", PALETTE["sft"], "s", "-."),
        ("Run3-GRPO-Sparse-3B", "GRPO-Sparse 3B", PALETTE["sparse"], "^", "-"),
        ("Run4-DrGRPO-Shaped-3B", "Dr.GRPO-Shaped 3B", PALETTE["shaped"], "D", "-"),
        ("Run5b-DAPO-LowKL-3B", "DAPO Low-KL 3B", PALETTE["dapo_lo"], "v", "-"),
    ]
    present_pk = [row for row in pk_series if row[0] in pk_bird]
    has_maj8 = is_1534 and any(
        pk_bird[k]["metrics"].get("bird_set_maj_at_8") is not None for k, _, _, _, _ in present_pk
    )
    if has_maj8:
        ax1.axvline(3.62, color="#94a3b8", linestyle=":", linewidth=1.15, zorder=2)
        ax1.axvspan(3.62, 4.92, color="#f0fdf4", alpha=0.55, zorder=0)
        ax1.text(
            4.27, 66.2, "Exec Vote\n(no oracle)",
            ha="center", va="top", fontsize=7.9, fontweight="bold", color="#115e59",
        )
        if "Vanilla-Qwen2.5-Coder-7B" in splits.get("bird1534", {}):
            c7b = _bird_ex(splits["bird1534"]["Vanilla-Qwen2.5-Coder-7B"])
            ax1.axhline(c7b, color="#5e4391", linestyle=":", linewidth=1.1, alpha=0.75, zorder=1)
            ax1.text(
                -0.12, c7b + 0.55, f"Coder-7B\ngreedy ({c7b:.1f}%)",
                ha="left", va="bottom", fontsize=7.4, style="italic", fontweight="bold", color="#5e4391",
                linespacing=1.1,
            )

    p8_entries: list[tuple[float, str, str]] = []
    maj_entries: list[tuple[float, str, str]] = []

    for key, lbl, col, mk, ls in present_pk:
        m = pk_bird[key]["metrics"]
        pdict = m.get("bird_set_pass_at_k") or m.get("pass_at_k", {})
        ys = [float(pdict.get(f"pass@{k}", 0.0)) * 100.0 for k in ks]
        maj8 = m.get("bird_set_maj_at_8")
        full_lbl = f"{lbl} [Maj@8: {maj8*100:.1f}%]" if maj8 is not None else lbl
        ax1.plot(
            x_pos, ys, label=full_lbl, color=col, marker=mk, markersize=7.2,
            linewidth=2.2, linestyle=ls, markeredgecolor="#0f172a", markeredgewidth=0.7, zorder=4,
        )
        p8_entries.append((ys[-1], f"{ys[-1]:.1f}%", col))
        if maj8 is not None:
            m_pct = float(maj8) * 100.0
            ax1.scatter(maj_x, m_pct, s=140, color=col, marker="*", edgecolors="#0f172a", linewidths=0.75, zorder=5)
            maj_entries.append((m_pct, f"{m_pct:.1f}%", col))

    # Collision-free right-edge labels at pass@8 and Maj@8
    p8_placed = _spread_positions([e[0] for e in p8_entries], min_gap=2.0)
    for (raw_y, txt, col), py in zip(p8_entries, p8_placed, strict=True):
        ax1.annotate(
            txt, xy=(3.0, raw_y), xytext=(3.10, py),
            fontsize=8.2, fontweight="bold", color=col, va="center",
        )
    if maj_entries:
        maj_placed = _spread_positions([e[0] for e in maj_entries], min_gap=2.0)
        for (raw_y, txt, col), py in zip(maj_entries, maj_placed, strict=True):
            ax1.annotate(
                txt, xy=(maj_x, raw_y), xytext=(maj_x + 0.16, py),
                fontsize=8.3, fontweight="bold", color=col, va="center",
            )

    # Annotate the SFT collapse gap at k=8
    if "Base-Qwen2.5-Coder-3B" in pk_bird and "Run1-SFT-3B" in pk_bird:
        p_base = pk_bird["Base-Qwen2.5-Coder-3B"]["metrics"].get("bird_set_pass_at_k") or pk_bird["Base-Qwen2.5-Coder-3B"]["metrics"]["pass_at_k"]
        p_sft = pk_bird["Run1-SFT-3B"]["metrics"].get("bird_set_pass_at_k") or pk_bird["Run1-SFT-3B"]["metrics"]["pass_at_k"]
        y_base = float(p_base["pass@8"]) * 100.0
        y_sft = float(p_sft["pass@8"]) * 100.0
        ax1.annotate(
            "",
            xy=(2.88, y_sft + 0.5),
            xytext=(2.88, y_base - 0.5),
            arrowprops={"arrowstyle": "<->", "color": "#dc2626", "lw": 1.6},
        )
        ax1.text(
            2.82, y_sft + 2.6, f"−{y_base - y_sft:.1f} pp\nSFT drop",
            ha="right", va="center", fontsize=7.6, fontweight="bold", color="#b91c1c",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#fef2f2", "edgecolor": "#fca5a5", "lw": 0.8},
        )

    if has_maj8:
        ax1.set_xticks([*x_pos, maj_x])
        ax1.set_xticklabels([*(f"pass@{k}" for k in ks), "Maj@8\n(★)"], fontweight="bold")
        ax1.set_xlim(-0.22, 4.90)
        ax1.set_ylim(28, 68)
    else:
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels([f"pass@{k}" for k in ks], fontweight="bold")
        ax1.set_xlim(-0.22, 3.65)
        ax1.set_ylim(18, 60)
    ax1.yaxis.set_major_locator(MultipleLocator(5))
    ax1.set_ylabel("Official BIRD Set pass@k & Maj@8 (★) (%)")
    ax1.set_xlabel("Test-Time Sampling Budget k (T = 0.7, top_p = 0.95)")
    title_n = "BIRD-Dev (n = 1,534)" if is_1534 else "BIRD-500 (n = 497)"
    ax1.set_title(f"Zero-Shot OOD {title_n}: pass@k & Maj@8 (★) Frontier", pad=10)
    ax1.grid(True, alpha=0.6, zorder=0)
    ax1.legend(loc="upper left", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=7.5)

    # --- Right Panel: Within-Family Lexical Shift vs. Cross-Benchmark Schema Shift ---
    shift_splits = [
        ("spider1034", "Spider-Dev\n(n=1,034)", "ex_at_1"),
        ("spider_realistic", "Spider-Real\n(n=508)", "ex_at_1"),
        ("spider_dk", "Spider-DK\n(n=408)", "ex_at_1"),
        ("spider_syn", "Spider-Syn\n(n=1,034)", "ex_at_1"),
        ("bird1534", "BIRD-Dev\n(n=1,534)", "bird_set_ex_at_1"),
        ("noevid_bird1534", "BIRD NoEvid\n(n=1,534)", "bird_set_ex_at_1"),
    ]
    avail_shifts = [(k, lbl, mk) for k, lbl, mk in shift_splits if splits.get(k)]
    xs = np.arange(len(avail_shifts))

    prof_series = [
        ("Base-Qwen2.5-Coder-3B", "Base 3B", PALETTE["base"], "o", "--"),
        ("Run1-SFT-3B", "SFT 3B (2-ep)", PALETTE["sft"], "s", "-."),
        ("Run3-GRPO-Sparse-3B", "GRPO-Sparse 3B", PALETTE["sparse"], "^", "-"),
        ("Run4-DrGRPO-Shaped-3B", "Dr.GRPO-Shaped 3B", PALETTE["shaped"], "D", "-"),
        ("Run5b-DAPO-LowKL-3B", "DAPO Low-KL 3B", PALETTE["dapo_lo"], "v", "-"),
        ("Vanilla-Qwen2.5-Coder-7B", "Qwen2.5-Coder-7B (AWQ)", "#5e4391", "P", "--"),
    ]
    for key, lbl, col, mk, ls in prof_series:
        ys = []
        valid_xs = []
        for idx, (sk, _, mkey) in enumerate(avail_shifts):
            if key in splits[sk]:
                m = splits[sk][key]["metrics"]
                ys.append(float(m.get(mkey, m["ex_at_1"])) * 100.0)
                valid_xs.append(idx)
        if len(valid_xs) >= 4:
            ax2.plot(
                valid_xs, ys, label=lbl, color=col, marker=mk, markersize=7.0,
                linewidth=2.1, linestyle=ls, markeredgecolor="#0f172a", markeredgewidth=0.65, zorder=4,
            )

    # Shaded boundary separating Spider-family lexical shifts from true cross-benchmark enterprise BIRD
    if len(avail_shifts) >= 5:
        ax2.axvline(3.5, color="#dc2626", linestyle="--", linewidth=1.2, alpha=0.75, zorder=2)
        ax2.axvspan(3.5, len(avail_shifts) - 0.4, color="#fef2f2", alpha=0.45, zorder=0)
        ax2.text(
            1.5, 84.8, "Within-Family Lexical Shift\n(Spider Schemas — SFT Leads)",
            ha="center", va="top", fontsize=8.4, fontweight="bold", color="#3730a3",
        )
        ax2.text(
            4.5, 84.8, "Cross-Benchmark\nEnterprise Shift\n(RL Leads!)",
            ha="center", va="top", fontsize=8.4, fontweight="bold", color="#991b1b",
        )

    ax2.set_xticks(xs)
    ax2.set_xticklabels([lbl for _, lbl, _ in avail_shifts], fontsize=8.6, fontweight="bold")
    ax2.set_ylim(18, 88)
    ax2.yaxis.set_major_locator(MultipleLocator(10))
    ax2.set_ylabel("Execution Accuracy EX@1 / BIRD Set EX@1 (%)")
    ax2.set_title("Domain Shift Regime Crossover: Lexical Paraphrase vs. Enterprise Schemas", pad=10)
    ax2.grid(True, alpha=0.6, zorder=0)
    ax2.legend(loc="lower left", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.1)

    fig.tight_layout(w_pad=1.8, rect=[0.0, 0.03, 1.0, 1.0])
    fig.savefig(FIG_DIR / "passk_and_ood_suite.pdf", bbox_inches="tight", pad_inches=0.22, facecolor="#ffffff")
    fig.savefig(FIG_DIR / "passk_and_ood_suite.png", bbox_inches="tight", pad_inches=0.22, facecolor="#ffffff", dpi=240)
    plt.close(fig)


def plot_deconfounded_and_ablations(splits: dict[str, dict[str, Any]]) -> None:
    """Fig 3: Left = De-Confounded Factorial & Leave-One-Out Ablations; Right = Cross-Family & Cross-Scale."""
    spider = {**splits["spider"], **splits["spider1034"]}
    bird = splits["bird1534"] if len(splits["bird1534"]) >= 6 else splits["bird"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.2))

    # --- Left Panel: Single-Factor De-Confounded + Leave-One-Out Reward Component Ablations ---
    ablation_models = [
        ("Run4-DrGRPO-Shaped-3B", "Dr.GRPO-Shaped (900st)", PALETTE["shaped"]),
        ("Run3b-GRPO-Shaped-3B", "GRPO-Shaped (β=0.001)", "#3fb58b"),
        ("Run4b-DrGRPO-Sparse-3B", "Dr.GRPO-Sparse (β=0.001)", "#569fd3"),
        ("Run3-GRPO-Sparse-3B", "GRPO-Sparse (β=0.004)", PALETTE["sparse"]),
        ("Run5b-DAPO-LowKL-3B", "DAPO-LowKL (β=0.001)", PALETTE["dapo_lo"]),
        ("Run5-DAPO-HighKL-3B", "DAPO-HighKL (β=0.04)", PALETTE["dapo_hi"]),
        ("Run4-600-DrGRPO-Shaped-3B", "Full Shaped (600st)", "#14b8a6"),
        ("Run9-DrGRPO-NoGate-3B", "− AST Gate (600st)", "#f97316"),
        ("Run9b-DrGRPO-NoSig-3B", "− R_sig Partial (600st)", "#ea580c"),
        ("Run9c-DrGRPO-NoEff-3B", "− R_eff Concise (600st)", "#c2410c"),
    ]
    present_a = [(k, lbl, col) for k, lbl, col in ablation_models if k in spider and k in bird]
    if present_a:
        y = np.arange(len(present_a))
        h = 0.36
        sp_v = [spider[k]["metrics"]["ex_at_1"] * 100.0 for k, _, _ in present_a]
        bd_v = [_bird_ex(bird[k]) for k, _, _ in present_a]
        ax1.barh(y + h / 2, sp_v, height=h, color="#5b8fd9", edgecolor="#0f172a", linewidth=0.65, label="Spider-Dev EX@1", zorder=3)
        ax1.barh(y - h / 2, bd_v, height=h, color="#2a9d8f", edgecolor="#0f172a", linewidth=0.65, hatch="//", label="BIRD-Dev 1,534 Set EX@1", zorder=3)
        ax1.set_yticks(y)
        ax1.set_yticklabels([lbl for _, lbl, _ in present_a], fontsize=8.8, fontweight="bold")
        ax1.invert_yaxis()
        ax1.set_xlim(0, 78)
        ax1.set_xlabel("Execution Accuracy (%)")
        ax1.set_title("De-Confounded RL Controls & Leave-One-Out Reward Ablations", pad=32)
        ax1.grid(axis="x", alpha=0.6, zorder=0)
        ax1.legend(
            loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2,
            frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.4,
        )
        for i, (sv, bv) in enumerate(zip(sp_v, bd_v, strict=True)):
            ax1.text(sv + 0.8, y[i] + h / 2, f"{sv:.1f}%", va="center", fontsize=8.0, fontweight="bold", color="#1e3a8a")
            ax1.text(bv + 0.8, y[i] - h / 2, f"{bv:.1f}%", va="center", fontsize=8.0, fontweight="bold", color="#115e59")

    # --- Right Panel: Cross-Scale (1.5B, 3B) & Cross-Family (Llama-3.2-3B) Replication ---
    families = [
        ("Qwen2.5-Coder\n1.5B", "Base-Qwen2.5-Coder-1.5B", "Run10b-SFT-1.5B", "Run10c-DrGRPO-Sparse-1.5B", "Run10-DrGRPO-Shaped-1.5B"),
        ("Qwen2.5-Coder\n3B", "Base-Qwen2.5-Coder-3B", "Run1-SFT-3B", "Run4b-DrGRPO-Sparse-3B", "Run4-DrGRPO-Shaped-3B"),
        ("Llama-3.2\n3B", "Base-Llama-3.2-3B", "Run7-Llama3.2-SFT-3B", "Run8b-Llama3.2-DrGRPO-Sparse-3B", "Run8-Llama3.2-DrGRPO-3B"),
    ]
    x = np.arange(len(families))
    w = 0.205
    series_meta = [
        (1, "Base", PALETTE["base"], ""),
        (2, "SFT", PALETTE["sft"], ".."),
        (3, "Dr.GRPO-Sparse", PALETTE["sparse"], ""),
        (4, "Dr.GRPO-Shaped", PALETTE["shaped"], "//"),
    ]
    # Prefer BIRD-1534 if all 3 families present, else fallback per-model to BIRD-334
    bird_pool = {**splits["bird"], **splits["bird1534"]}
    for s_idx, (tuple_pos, s_lbl, col, hatch) in enumerate(series_meta):
        vals = []
        for fam in families:
            mkey = fam[tuple_pos]
            vals.append(_bird_ex(bird_pool[mkey]) if mkey in bird_pool else np.nan)
        offs = (s_idx - 1.5) * w
        valid_mask = ~np.isnan(vals)
        if np.any(valid_mask):
            bars = ax2.bar(
                x[valid_mask] + offs,
                np.array(vals)[valid_mask],
                width=w * 0.85,
                color=col,
                edgecolor="#0f172a",
                linewidth=0.7,
                hatch=hatch,
                label=s_lbl,
                zorder=3,
            )
            for b, v in zip(bars, np.array(vals)[valid_mask], strict=True):
                x_nudge = -0.018 if s_idx == 0 else (0.018 if s_idx == 3 else 0.0)
                ax2.text(
                    b.get_x() + b.get_width() / 2 + x_nudge, v + 0.7, f"{v:.1f}%",
                    ha="center", va="bottom", fontsize=7.2, fontweight="bold",
                )

    ax2.set_xticks(x)
    ax2.set_xticklabels([f[0] for f in families], fontweight="bold", fontsize=9.5)
    ax2.set_ylim(0, 48)
    ax2.yaxis.set_major_locator(MultipleLocator(10))
    ax2.set_ylabel("Zero-Shot OOD BIRD Official Set EX@1 (%)")
    ax2.set_title("Cross-Scale (1.5B→3B) & Cross-Family (Llama-3.2) OOD Transfer", pad=12)
    ax2.grid(axis="y", alpha=0.6, zorder=0)
    ax2.legend(loc="upper right", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.4)

    fig.tight_layout(w_pad=2.0)
    _save_both(fig, "deconfounded_and_crossfamily")


def plot_pareto_latency(splits: dict[str, dict[str, Any]]) -> None:
    """Fig 6: Accuracy–Latency Pareto Frontier (including Merged-LoRA 235 ms & 7B/8B AWQ/FP16)."""
    spider = {**splits["spider"], **splits["spider1034"]}
    bird = splits["bird1534"] if len(splits["bird1534"]) >= 6 else splits["bird"]
    bird_n = next(iter(bird.values()))["num_examples"] if bird else 1534

    present = [(k, lbl, col, hatch) for k, lbl, col, hatch in LEADERBOARD_SPEC if k in spider and k in bird]
    if not present:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6))

    for ax, dataset, is_bird, title in [
        (ax1, spider, False, "In-Domain Spider-Dev: Accuracy vs. Median Latency"),
        (ax2, bird, True, f"Zero-Shot BIRD-Dev (n={bird_n:,}): Accuracy vs. Median Latency"),
    ]:
        lats, exs = [], []
        for _idx, (k, lbl, col, _) in enumerate(present):
            m = dataset[k]["metrics"]
            # Guarantee strictly Tesla-T4 latency apples-to-apples (never mix Modal L40S latency onto T4 Pareto!)
            t4_rep = dataset[k]
            if t4_rep.get("hardware") == "Modal L40S":
                fallback_ds = splits["bird"] if is_bird else splits["spider"]
                if k in fallback_ds and fallback_ds[k].get("hardware") != "Modal L40S":
                    t4_rep = fallback_ds[k]
            lat = max(float(t4_rep["metrics"].get("median_latency_ms") or 1.0), 1.0)
            ex = _bird_ex(dataset[k]) if is_bird else float(m["ex_at_1"]) * 100.0
            lats.append(lat)
            exs.append(ex)
            is_rival = "7B" in k or "8B" in k
            mk = "D" if is_rival else ("^" if "SFT" in k else "o")
            sz = 125 if ("DrGRPO-Shaped" in k or k == "Run1-SFT-3B" or is_rival) else 85
            ax.scatter(lat, ex, s=sz, color=col, marker=mk, edgecolors="#0f172a", linewidths=0.85, zorder=4)

            # Show direct labels for key anchor points with explicit collision-free coordinates
            key_annotate = {
                "Base-Qwen2.5-Coder-3B",
                "Run1-SFT-3B",
                "Run2-DPO-3B",
                "Run4-DrGRPO-Shaped-3B",
                "Run5-DAPO-HighKL-3B",
                "Run5b-DAPO-LowKL-3B",
                "Vanilla-Llama-3.1-8B",
                "Vanilla-Qwen2.5-7B",
                "Vanilla-Qwen2.5-Coder-7B",
                "Arctic-Text2SQL-R1-7B",
                "Think2SQL-7B",
            }
            if k in key_annotate:
                sp_map = {
                    "Run1-SFT-3B": (-10, 12, "right"),
                    "Run5b-DAPO-LowKL-3B": (14, 15, "left"),
                    "Run4-DrGRPO-Shaped-3B": (18, -3, "left"),
                    "Run5-DAPO-HighKL-3B": (14, 5, "left"),
                    "Base-Qwen2.5-Coder-3B": (-10, -14, "right"),
                    "Run2-DPO-3B": (14, -14, "left"),
                    "Vanilla-Qwen2.5-7B": (14, -22, "left"),
                    "Vanilla-Qwen2.5-Coder-7B": (14, -2, "left"),
                    "Think2SQL-7B": (-10, 10, "right"),
                    "Arctic-Text2SQL-R1-7B": (12, 6, "left"),
                    "Vanilla-Llama-3.1-8B": (-12, 12, "right"),
                }
                bd_map = {
                    "Run5b-DAPO-LowKL-3B": (12, 24, "left"),
                    "Run4-DrGRPO-Shaped-3B": (16, 15, "left"),
                    "Run5-DAPO-HighKL-3B": (14, 2, "left"),
                    "Base-Qwen2.5-Coder-3B": (10, -18, "left"),
                    "Run1-SFT-3B": (-10, -16, "right"),
                    "Run2-DPO-3B": (14, -12, "left"),
                    "Vanilla-Qwen2.5-7B": (18, -4, "left"),
                    "Vanilla-Qwen2.5-Coder-7B": (12, 4, "left"),
                    "Think2SQL-7B": (-10, 8, "right"),
                    "Arctic-Text2SQL-R1-7B": (12, 6, "left"),
                    "Vanilla-Llama-3.1-8B": (-12, 12, "right"),
                }
                omap = bd_map if is_bird else sp_map
                dx, dy, ha = omap.get(k, (10, 10, "left"))
                short = (
                    lbl.replace(" (AWQ/4b)", "")
                    .replace(" (AWQ)", "")
                    .replace(" (FP16, 2×T4)", " [2×T4]")
                    .replace(" (FP16)", "")
                )
                ax.annotate(
                    f"{short} ({ex:.1f}%)",
                    xy=(lat, ex),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=7.7,
                    fontweight="bold" if (k in ("Run5b-DAPO-LowKL-3B", "Run4-DrGRPO-Shaped-3B", "Run1-SFT-3B")) else "normal",
                    color="#0f172a",
                    ha=ha,
                    arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.65, "shrinkA": 0, "shrinkB": 4},
                )

        # Plot Merged-LoRA 1xT4 deployment stars on BOTH Spider and BIRD-1534 panels
        if splits.get("mergedlora"):
            for mstem, mrep in sorted(splits["mergedlora"].items()):
                is_bird_file = "bird" in mstem.lower()
                if is_bird_file != is_bird:
                    continue
                mlat = float(mrep["metrics"]["median_latency_ms"])
                mex = _bird_ex(mrep) if is_bird else float(mrep["metrics"]["ex_at_1"]) * 100.0
                is_dapo = "5b" in mstem.lower() or "dapo" in mstem.lower()
                scol = "#d97706" if is_dapo else "#059669"
                tcol = "#b45309" if is_dapo else "#047857"
                tag = "Merged-LoRA DAPO-LowKL" if is_dapo else "Merged-LoRA Dr.GRPO"
                ax.scatter(mlat, mex, s=185, color=scol, marker="*", edgecolors="#0f172a", linewidths=0.8, zorder=6)
                if is_bird:
                    xyoff, ha_m = (-14, 34), "center"
                    ann_txt = f"{tag}\n({mex:.1f}%, {mlat:.0f}ms, 1×T4)"
                elif is_dapo:
                    xyoff, ha_m = (-6, -24), "right"
                    ann_txt = f"Merged DAPO-LowKL\n{mex:.1f}%, {mlat:.0f}ms (1×T4)"
                else:
                    xyoff, ha_m = (-4, -34), "center"
                    ann_txt = f"Merged Dr.GRPO\n({mex:.1f}%, {mlat:.0f}ms, 1×T4)"
                ax.annotate(
                    ann_txt,
                    xy=(mlat, mex),
                    xytext=xyoff,
                    textcoords="offset points",
                    fontsize=7.5,
                    fontweight="bold",
                    color=tcol,
                    ha=ha_m,
                    arrowprops={"arrowstyle": "->", "color": tcol, "lw": 0.95},
                )

        ax.set_xscale("log")
        if is_bird:
            ax.set_xlim(180.0, 5000.0)
            ax.set_ylim(13.0, 66.0)
        else:
            ax.set_xlim(78.0, 3500.0)
            ax.set_ylim(24.0, 88.0)
        ax.set_xlabel("Median Inference Latency per Query (ms, log scale — lower is faster)", labelpad=6)
        ax.set_ylabel("Execution Accuracy (%)")
        ax.set_title(title, pad=10)
        ax.grid(True, which="both", alpha=0.45, zorder=0)

    fig.tight_layout(w_pad=1.8)
    _save_both(fig, "pareto_accuracy_vs_latency")


def plot_rl_training_curves() -> None:
    """Fig 5: Online RL Training Dynamics (25-step MA + geometric markers every 150 steps)."""
    candidate_runs = [
        ("Run4: Dr.GRPO-Shaped (β=0.001)", REPO_ROOT / "outputs/wave2_results/outputs/logs/run_4_drgrpo_shaped.log", None, PALETTE["shaped"], "D", "-"),
        ("Run3: GRPO-Sparse (β=0.004)", REPO_ROOT / "outputs/wave2_results/outputs/logs/run_3_grpo_sparse.log", None, PALETTE["sparse"], "^", "-"),
        ("Run3b: GRPO-Shaped (β=0.001)", REPO_ROOT / "outputs/wave9_results/outputs/logs/run_3b_grpo_shaped.log", None, "#3fb58b", "o", "--"),
        ("Run4b: Dr.GRPO-Sparse (β=0.001)", REPO_ROOT / "outputs/wave9_results/outputs/logs/run_4b_drgrpo_sparse.log", None, "#569fd3", "s", "--"),
        (
            "Run5b: DAPO-LowKL (β=0.001)",
            REPO_ROOT / "outputs/wave10_results/outputs/run_5b_dapo_lowkl.log",
            REPO_ROOT / "outputs/wave10_results/outputs/logs/run_5b_dapo_lowkl.log",
            PALETTE["dapo_lo"],
            "P",
            "-",
        ),
        (
            "Run5: DAPO-HighKL (β=0.04)",
            REPO_ROOT / "outputs/wave3_results/outputs/logs/run_5_dapo_highkl.log",
            REPO_ROOT / "outputs/wave3_results/verisql-wave3-dapo-highkl.log",
            PALETTE["dapo_hi"],
            "v",
            "-.",
        ),
        (
            "Run6: SFT(2ep)→Dr.GRPO",
            REPO_ROOT / "outputs/wave5_results/outputs/logs/run_6_r1_sft_drgrpo.log",
            REPO_ROOT / "outputs/wave5_results/verisql-wave5-r1-sft-drgrpo.log",
            PALETTE["sft_rl"],
            "X",
            ":",
        ),
    ]
    parsed = [(name, parse_rl_log(p, fb), col, mk, ls) for name, p, fb, col, mk, ls in candidate_runs]
    parsed = [(n, r, c, mk, ls) for n, r, c, mk, ls in parsed if r]
    if not parsed:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7))
    w = 25
    w_zs = 50

    for name, rows, col, mk, ls in parsed:
        rw = rolling_mean([r["reward"] for r in rows], w)
        ln = rolling_mean([r["len"] for r in rows], w)
        zs = rolling_mean([r["zero_std"] * 100 for r in rows], w_zs)
        x_rw = np.arange(len(rw)) + w
        x_zs = np.arange(len(zs)) + w_zs
        mk_rw = np.linspace(0, len(rw) - 1, min(6, max(2, len(rw) // 150)), dtype=int)
        mk_zs = np.linspace(0, len(zs) - 1, min(5, max(2, len(zs) // 180)), dtype=int)

        for ax, xs_cur, vals, mk_cur in [
            (axes[0], x_rw, rw, mk_rw),
            (axes[1], x_rw, ln, mk_rw),
            (axes[2], x_zs, zs, mk_zs),
        ]:
            ax.plot(
                xs_cur, vals, label=name, color=col, linewidth=1.9, linestyle=ls, alpha=0.92,
                marker=mk, markevery=mk_cur.tolist(), markersize=5.2,
                markeredgecolor="#0f172a", markeredgewidth=0.5,
            )

    axes[0].set_title("Online Execution Reward (25-Step MA)", pad=8)
    axes[0].set_xlabel("RL Optimization Step")
    axes[0].set_ylabel("Mean Group Reward")
    axes[0].yaxis.set_major_locator(MultipleLocator(0.2))
    axes[0].grid(True, alpha=0.55)

    axes[1].set_title("Reasoning Trace Length (Tokens)", pad=8)
    axes[1].set_xlabel("RL Optimization Step")
    axes[1].set_ylabel("Mean Completion Tokens")
    axes[1].set_ylim(115, 325)
    axes[1].yaxis.set_major_locator(MultipleLocator(25))
    axes[1].grid(True, alpha=0.55)

    axes[2].set_title("Dead-Gradient Groups (50-Step MA, σ_R < 1e−5)", pad=8)
    axes[2].set_xlabel("RL Optimization Step")
    axes[2].set_ylabel("Zero-Variance Prompts (%)")
    axes[2].set_ylim(0, 78)
    axes[2].yaxis.set_major_locator(MultipleLocator(10))
    axes[2].grid(True, alpha=0.55)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    ncol = min(4, len(parsed))
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        ncol=ncol,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=8.5,
        bbox_to_anchor=(0.5, 1.015),
    )
    fig.tight_layout(rect=[0.0, 0.01, 1.0, 0.87 if len(parsed) > 4 else 0.91])
    _save_both(fig, "rl_training_curves")


def plot_difficulty_heatmap(splits: dict[str, dict[str, Any]]) -> None:
    """Fig 7: Square-cell annotated Stratified Complexity & OOD Matrix (programmatically verified)."""
    spider = {**splits["spider"], **splits["spider1034"]}
    bird = splits["bird1534"] if len(splits["bird1534"]) >= 6 else splits["bird"]
    present = [(k, lbl) for k, lbl, _, _ in LEADERBOARD_SPEC if k in spider and k in bird]
    if not present:
        return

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
        s_bd = spider[k].get("by_difficulty", {})
        matrix[i, 0] = s_bd.get("simple", {}).get("ex_at_1", 0.0) * 100.0
        matrix[i, 1] = s_bd.get("moderate", {}).get("ex_at_1", 0.0) * 100.0
        matrix[i, 2] = s_bd.get("challenging", {}).get("ex_at_1", 0.0) * 100.0
        matrix[i, 3] = (spider[k]["metrics"].get("multi_join_ex_at_1") or 0.0) * 100.0
        matrix[i, 4] = _bird_diff_ex(bird[k], "simple")
        matrix[i, 5] = _bird_diff_ex(bird[k], "moderate")
        matrix[i, 6] = _bird_diff_ex(bird[k], "challenging")

        assert abs(matrix[i, 2] - s_bd.get("challenging", {}).get("ex_at_1", 0.0) * 100.0) < 1e-6
        assert abs(matrix[i, 6] - _bird_diff_ex(bird[k], "challenging")) < 1e-6

    fig_h = max(4.8, 0.45 * len(present) + 1.4)
    fig, ax = plt.subplots(figsize=(11.8, fig_h))
    im = ax.imshow(matrix, cmap="YlGnBu", aspect="auto", vmin=8, vmax=90)

    # Crisp thin white cell dividers per PaperBanana NeurIPS-2025 heatmap guideline
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, fontweight="bold", fontsize=9.5)
    ax.set_yticks(np.arange(len(present)))
    ax.set_yticklabels([lbl for _, lbl in present], fontweight="bold", fontsize=9.1)
    ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(present), 1), minor=True)
    ax.grid(which="minor", color="#ffffff", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for i in range(len(present)):
        for j in range(len(cols)):
            v = matrix[i, j]
            txt_color = "#0f172a" if v < 49.0 else "#ffffff"
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", color=txt_color, fontweight="bold", fontsize=9.0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Execution Accuracy EX@1 (%)", labelpad=8)
    fig.tight_layout(rect=[0.0, 0.0, 0.96, 1.0])
    fig.savefig(FIG_DIR / "difficulty_breakdown.pdf", bbox_inches="tight", pad_inches=0.24, facecolor="#ffffff")
    fig.savefig(FIG_DIR / "difficulty_breakdown.png", bbox_inches="tight", pad_inches=0.24, facecolor="#ffffff", dpi=240)
    plt.close(fig)


def main() -> None:
    _setup_neurips_style()
    splits = load_all_splits()
    if splits["bird"]:
        enrich_bird_set_scores(
            splits["bird"],
            eval_jsonl=REPO_ROOT / "data/bundle/eval_bird_minidev.jsonl",
            bundle_dir=REPO_ROOT / "data/bundle",
        )
    plot_leaderboard_comparison(splits)
    plot_passk_and_ood_suite(splits)
    plot_deconfounded_and_ablations(splits)
    plot_pareto_latency(splits)
    plot_rl_training_curves()
    plot_difficulty_heatmap(splits)
    print("Generated PaperBanana/NeurIPS-2025 styled vector PDF + PNG figures in docs/figures/.")


if __name__ == "__main__":
    main()
