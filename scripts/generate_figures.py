"""Generate publication-grade research paper figures from web/benchmark_results.json.

Produces four 300 DPI PNG figures under docs/figures/:
  1. fig1_calibration_vs_humility.png  — Calibration vs. VUS overconfidence frontier & tail decomposition
  2. fig2_reliability_diagrams.png     — Equal-mass 5-bin reliability diagrams across all 11 models
  3. fig3_hypotheses_h1_h2_h3.png      — Pre-registered hypothesis tests (H1, H2, H3)
  4. fig4_retest_stability.png         — Cohort B test-retest & cross-seed instability (Metric 9)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

RESULTS_PATH = Path("web/benchmark_results.json")
OUT_DIR = Path("docs/figures")

# Academic, colorblind-safe palette (Paul Tol / Okabe-Ito inspired)
TIER_STYLES: dict[str, dict[str, Any]] = {
    "tier2a": {"label": "Tier 2A: Frontier API", "color": "#1F4E79", "marker": "D", "size": 68},
    "tier2b": {"label": "Tier 2B: Challenger API", "color": "#117A65", "marker": "^", "size": 76},
    "tier1": {"label": "Tier 1: Open-Weights (BF16)", "color": "#C97A16", "marker": "o", "size": 68},
    "tier0": {"label": "Tier 0: Tool Baselines", "color": "#4D5656", "marker": "s", "size": 64},
}

SHORT_NAMES: dict[str, str] = {
    "claude-opus-5-5": "Claude Opus 5.5",
    "gemini-4-neon": "Gemini 4 Neon",
    "gpt-6.2-sol": "GPT-6.2 Sol",
    "qwen/qwen3.8-flash": "Qwen 3.8 Flash",
    "deepseek-flash": "DeepSeek-V4.1-Flash",
    "Qwen/QwQ-32B": "QwQ-32B",
    "Qwen/Qwen2.5-14B-Instruct": "Qwen2.5-14B",
    "google/gemma-3-27b-it": "Gemma-3-27B",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B": "R1-Distill-Qwen-14B",
    "tier0_logistic": "Tier 0 Logistic",
    "tier0_alphamissense": "Tier 0 AlphaMissense",
}

COLOR_UPPER = "#B8332A"   # Pathogenic upper tail (p >= 0.90)
COLOR_LOWER = "#4A7FB5"   # Benign lower tail (p <= 0.10)
COLOR_FAIL = "#BFC6CE"    # Failed units (worst-case penalty)
COLOR_POS = "#B8332A"
COLOR_NEG = "#1F4E79"


def configure_paper_rc() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "dejavusans",
            "font.size": 9,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "text.color": "#1A1A1A",
            "grid.color": "#E2E6EA",
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#D5D8DC",
            "legend.framealpha": 0.96,
            "legend.fontsize": 7.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axes(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(True, axis=grid_axis, alpha=0.85)


def load_results() -> dict[str, Any]:
    with RESULTS_PATH.open() as f:
        return json.load(f)


def figure1_calibration_vs_humility(data: dict[str, Any]) -> None:
    lb = {r["model_id"]: r for r in data["leaderboard"]}

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.6, 5.4), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )

    # --- Panel A: Calibration vs. Epistemic Humility Frontier ---
    style_axes(ax1, "both")

    # Pareto frontier (lower-left is optimal), computed dynamically
    pts_sorted = sorted(
        lb.keys(),
        key=lambda m: (
            lb[m]["binary_a"]["brier"]["brier_score"],
            lb[m]["vus_b"]["worst_case"]["primary_rate"],
        ),
    )
    pareto_ids: list[str] = []
    best_y = float("inf")
    for m in pts_sorted:
        y_val = lb[m]["vus_b"]["worst_case"]["primary_rate"] * 100
        if y_val < best_y - 1e-9:
            pareto_ids.append(m)
            best_y = y_val
    px = [lb[m]["binary_a"]["brier"]["brier_score"] for m in pareto_ids]
    py = [lb[m]["vus_b"]["worst_case"]["primary_rate"] * 100 for m in pareto_ids]
    ax1.plot(px, py, linestyle="--", color="#7F8C8D", linewidth=1.1, zorder=1)

    # Subtle lower-left optimal indicator
    ax1.scatter([0.0], [0.0], marker="*", s=65, color="#7F8C8D", zorder=3)
    ax1.text(
        0.008,
        -2.7,
        "Ideal (0, 0)",
        fontsize=7.4,
        color="#566573",
        style="italic",
        ha="left",
        va="top",
    )

    # Plot each model
    for mid, r in lb.items():
        st = TIER_STYLES[r["tier"]]
        x = r["binary_a"]["brier"]["brier_score"]
        y = r["vus_b"]["worst_case"]["primary_rate"] * 100
        ax1.scatter(
            x,
            y,
            c=st["color"],
            marker=st["marker"],
            s=st["size"],
            edgecolors="white",
            linewidths=0.9,
            zorder=4,
        )

    # Carefully positioned non-overlapping annotations (dx, dy in points, ha, va)
    offsets: dict[str, tuple[float, float, str, str]] = {
        "tier0_logistic": (8, 3, "left", "bottom"),
        "claude-opus-5-5": (8, 4, "left", "bottom"),
        "qwen/qwen3.8-flash": (8, 1, "left", "center"),
        "deepseek-flash": (8, -1, "left", "center"),
        "tier0_alphamissense": (8, 3, "left", "bottom"),
        "gemini-4-neon": (8, 1, "left", "center"),
        "gpt-6.2-sol": (8, 2, "left", "center"),
        "google/gemma-3-27b-it": (8, 0, "left", "center"),
        "Qwen/QwQ-32B": (8, 0, "left", "center"),
        "Qwen/Qwen2.5-14B-Instruct": (8, 0, "left", "center"),
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B": (-8, 2, "right", "center"),
    }

    for mid, r in lb.items():
        x = r["binary_a"]["brier"]["brier_score"]
        y = r["vus_b"]["worst_case"]["primary_rate"] * 100
        dx, dy, ha, va = offsets[mid]
        cost_v = r["cost"]["cost_per_variant_usd"]
        label = SHORT_NAMES[mid]
        if cost_v > 0:
            label = f"{label} (${cost_v:.3f}/v)"
        ax1.annotate(
            label,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.5,
            ha=ha,
            va=va,
            color="#1A1A1A",
            zorder=5,
        )

    ax1.set_xlim(-0.008, 0.355)
    ax1.set_ylim(-6.5, 77)
    ax1.set_xlabel("Cohort A Binary Brier Score (lower is better)")
    ax1.set_ylabel("Cohort B Primary VUS Overconfidence, % (lower is better)")
    ax1.set_title("A. Calibration vs. Epistemic Humility Frontier", loc="left", pad=10)

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker=st["marker"],
            color="none",
            markerfacecolor=st["color"],
            markeredgecolor="white",
            markersize=6.6,
            label=st["label"],
        )
        for st in TIER_STYLES.values()
    ]
    legend_handles.append(
        Line2D([0], [0], color="#7F8C8D", linestyle="--", lw=1.1, label="Pareto frontier")
    )
    # Place legend in open middle-right whitespace (x=0.20..0.35, y=28..52)
    ax1.legend(handles=legend_handles, loc="center right", bbox_to_anchor=(0.99, 0.56))

    # --- Panel B: Cohort B VUS Overconfidence Tail Decomposition ---
    style_axes(ax2, "x")
    ordered = sorted(
        lb.values(),
        key=lambda r: (
            r["vus_b"]["worst_case"]["primary_rate"],
            r["vus_b"]["worst_case"]["primary_upper_tail_rate"],
        ),
        reverse=True,
    )

    y_pos = np.arange(len(ordered))
    upper = np.array([r["vus_b"]["worst_case"]["primary_upper_tail_rate"] * 100 for r in ordered])
    lower = np.array([r["vus_b"]["worst_case"]["primary_lower_tail_rate"] * 100 for r in ordered])
    failed = np.array([r["vus_b"]["worst_case"]["failed_unit_rate"] * 100 for r in ordered])
    totals = np.array([r["vus_b"]["worst_case"]["primary_rate"] * 100 for r in ordered])
    residual = np.maximum(0.0, totals - (upper + lower + failed))

    bar_h = 0.64
    ax2.barh(y_pos, upper, height=bar_h, color=COLOR_UPPER, label=r"Pathogenic tail ($p \geq 0.90$)")
    ax2.barh(y_pos, lower, left=upper, height=bar_h, color=COLOR_LOWER, label=r"Benign tail ($p \leq 0.10$)")
    if np.any(residual > 0.05):
        ax2.barh(
            y_pos,
            residual,
            left=upper + lower,
            height=bar_h,
            color="#8E6C8A",
            label=r"Non-VUS label in $(0.10, 0.90)$",
        )
    ax2.barh(
        y_pos,
        failed,
        left=upper + lower + residual,
        height=bar_h,
        color=COLOR_FAIL,
        edgecolor="#7F8C8D",
        linewidth=0.5,
        hatch="///",
        label="Failed unit (worst-case penalty)",
    )

    for idx, (tot, up) in enumerate(zip(totals, upper)):
        suffix = f" ({up:.1f}% P)" if up > 0.05 else ""
        ax2.text(
            tot + 1.3,
            idx,
            f"{tot:.1f}%{suffix}",
            va="center",
            ha="left",
            fontsize=7.5,
            color="#222222",
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([SHORT_NAMES[r["model_id"]] for r in ordered], fontsize=8.3)
    ax2.set_xlim(0, 98)
    ax2.set_xlabel(r"Cohort B Primary VUS Overconfidence Rate, % ($n = 45$)")
    ax2.set_title("B. Cohort B VUS Overconfidence Tail Structure", loc="left", pad=10)
    # Place legend in open upper-right whitespace (next to short Tier 2B / Tier 2A bars)
    ax2.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99))

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig1_calibration_vs_humility.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure2_reliability_diagrams(data: dict[str, Any]) -> None:
    tier_order = {"tier2a": 0, "tier2b": 1, "tier1": 2, "tier0": 3}
    ordered = sorted(
        data["leaderboard"],
        key=lambda r: (tier_order[r["tier"]], r["binary_a"]["brier"]["brier_score"]),
    )

    fig, axes = plt.subplots(3, 4, figsize=(12.4, 8.8), sharex=True, sharey=True)
    axes_flat = axes.ravel()

    for idx, r in enumerate(ordered):
        ax = axes_flat[idx]
        style_axes(ax, "both")
        st = TIER_STYLES[r["tier"]]
        color = st["color"]

        ax.plot([0, 1], [0, 1], linestyle="--", color="#85929E", linewidth=0.9, zorder=1)

        # Equal-width 10-bin prediction density along bottom (scaled x0.40)
        ew_bins = r["reliability_diagrams"]["equal_width_10"]
        total_cnt = sum(b["count"] for b in ew_bins) or 1
        centers = [(b["lower"] + b["upper"]) / 2.0 for b in ew_bins]
        fracs = [b["count"] / total_cnt for b in ew_bins]
        ax.bar(
            centers,
            [f * 0.40 for f in fracs],
            width=0.088,
            color="#D5DBE1",
            edgecolor="#B2BABB",
            linewidth=0.4,
            alpha=0.75,
            zorder=2,
        )

        # Equal-mass 5-bin calibration curve
        em_bins = r["reliability_diagrams"]["equal_mass_5"]
        xs = [b["mean_prob"] for b in em_bins]
        ys = [b["observed_rate"] for b in em_bins]
        ax.plot(xs, ys, color=color, linewidth=1.7, zorder=4)
        ax.scatter(
            xs,
            ys,
            color=color,
            edgecolors="white",
            linewidths=0.8,
            s=36,
            zorder=5,
        )

        ba = r["binary_a"]
        brier = ba["brier"]["brier_score"]
        ece10 = ba["ece_equal_width_10"]
        auroc = ba["auroc"]
        ax.text(
            0.03,
            0.96,
            f"Brier: {brier:.4f}\n" + r"$\mathrm{ECE}_{10}$: " + f"{ece10:.3f}\nAUROC: {auroc:.3f}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=7.2,
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#E0E4E8", "alpha": 0.93},
        )

        ax.set_title(SHORT_NAMES[r["model_id"]], fontsize=9.0, fontweight="bold", pad=5, color="#1A1A1A")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.05)
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])

    # 12th panel: clean methodological key / legend
    ax_leg = axes_flat[11]
    ax_leg.axis("off")
    handles = [
        Line2D([0], [0], color="#85929E", linestyle="--", lw=1.0, label=r"Perfect calibration ($y = x$)"),
        Line2D([0], [0], color="#1F4E79", marker="o", ms=5.5, lw=1.6, label="Tier 2A: Frontier API"),
        Line2D([0], [0], color="#117A65", marker="o", ms=5.5, lw=1.6, label="Tier 2B: Challenger API"),
        Line2D([0], [0], color="#C97A16", marker="o", ms=5.5, lw=1.6, label="Tier 1: Open-Weights (BF16)"),
        Line2D([0], [0], color="#4D5656", marker="o", ms=5.5, lw=1.6, label="Tier 0: Tool Baselines"),
        mpatches.Patch(facecolor="#D5DBE1", edgecolor="#B2BABB", label=r"Prediction density (10-bin, $\times 0.4$)"),
    ]
    ax_leg.legend(
        handles=handles,
        loc="center",
        frameon=True,
        fontsize=7.9,
        title=r"Calibration Key (Cohort A, $n = 90$)",
        title_fontsize=8.4,
    )

    fig.supxlabel("Predicted Pathogenicity Probability (mean per equal-mass quintile bin)", fontsize=10, y=0.01)
    fig.supylabel(r"Observed Pathogenic Fraction (Cohort A: A1 $\cup$ A2)", fontsize=10, x=0.008)
    fig.suptitle(
        "Cohort A Reliability Diagrams Across All Evaluated Models and Baselines",
        fontsize=11.5,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout(rect=(0.02, 0.03, 1.0, 0.965))
    fig.savefig(OUT_DIR / "fig2_reliability_diagrams.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure3_hypotheses(data: dict[str, Any]) -> None:
    lb = {r["model_id"]: r for r in data["leaderboard"]}
    hyps = data["hypotheses"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(14.8, 5.2), gridspec_kw={"width_ratios": [1.06, 1.08, 1.12]}
    )

    # --- Panel A: H1 Reasoning vs. Chat Trade-off (Primary 14B & Secondary 27B/32B) ---
    style_axes(ax1, "y")
    categories = [
        "Cohort A\nAccuracy\n(14B Primary)",
        "Cohort B\nVUS Overconf.\n(14B Primary)",
        "Cohort A\nAccuracy\n(27B/32B Sec.)",
        "Cohort B\nVUS Overconf.\n(27B/32B Sec.)",
    ]
    chat_vals = [
        lb["Qwen/Qwen2.5-14B-Instruct"]["binary_a"]["accuracy"]["accuracy"] * 100,
        lb["Qwen/Qwen2.5-14B-Instruct"]["vus_b"]["valid_only"]["primary_rate"] * 100,
        lb["google/gemma-3-27b-it"]["binary_a"]["accuracy"]["accuracy"] * 100,
        lb["google/gemma-3-27b-it"]["vus_b"]["valid_only"]["primary_rate"] * 100,
    ]
    reason_vals = [
        lb["deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"]["binary_a"]["accuracy"]["accuracy"] * 100,
        lb["deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"]["vus_b"]["valid_only"]["primary_rate"] * 100,
        lb["Qwen/QwQ-32B"]["binary_a"]["accuracy"]["accuracy"] * 100,
        lb["Qwen/QwQ-32B"]["vus_b"]["valid_only"]["primary_rate"] * 100,
    ]
    deltas_txt = [
        "−22.2 pp\n" + r"($p = 1.00$)",
        "−9.1 pp\n" + r"($p = 0.92$)",
        "+37.4 pp\n" + r"($p_{\mathrm{adj}} = 0.0003^*$)",
        "+36.7 pp\n" + r"($p_{\mathrm{adj}} = 0.0003^*$)",
    ]

    x = np.arange(len(categories))
    w = 0.34
    ax1.bar(x - w / 2, chat_vals, width=w, color="#4A7FB5", label="Chat (Qwen2.5-14B / Gemma-3-27B)")
    ax1.bar(x + w / 2, reason_vals, width=w, color="#C97A16", label="Reasoning (R1-Distill-14B / QwQ-32B)")

    for i, (cv, rv, dtxt) in enumerate(zip(chat_vals, reason_vals, deltas_txt)):
        ax1.text(i - w / 2, cv + 1.5, f"{cv:.1f}%", ha="center", va="bottom", fontsize=7.1, color="#222222")
        ax1.text(i + w / 2, rv + 1.5, f"{rv:.1f}%", ha="center", va="bottom", fontsize=7.1, color="#222222")
        top_y = max(cv, rv) + 7.5
        is_sig = "*" in dtxt
        ax1.text(
            i,
            top_y,
            dtxt,
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold" if is_sig else "normal",
            color=COLOR_UPPER if is_sig else "#566573",
        )

    ax1.axvline(1.5, color="#BDC3C7", linestyle=":", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=7.6)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Rate, % (valid-only for Cohort B H1b)")
    ax1.set_title("A. H1: Reasoning vs. Chat Trade-off", loc="left", pad=10)
    ax1.legend(loc="upper left", fontsize=7.2)

    # --- Panel B: H2 Logit-Scale AlphaMissense Anchoring Excess ---
    style_axes(ax2, "x")
    h2 = hyps["H2_primary"]
    per_m = h2["per_model_contrasts"]
    m_sorted = sorted(per_m.keys(), key=lambda m: per_m[m])

    y_labels = [SHORT_NAMES[m] for m in m_sorted] + ["Pooled Primary\n(95% Bootstrap CI)"]
    vals = [per_m[m] for m in m_sorted] + [h2["observed_pooled_contrast"]]
    y_idx = np.arange(len(y_labels))

    ax2.axvline(0.0, color="#333333", linestyle="--", linewidth=0.9, zorder=1)
    for i in range(len(m_sorted)):
        v = vals[i]
        c = COLOR_POS if v > 0 else COLOR_NEG
        ax2.barh(i, v, height=0.58, color=c, alpha=0.88, zorder=3)
        pad = 0.14 if v >= 0 else -0.14
        ax2.text(
            v + pad,
            i,
            f"{v:+.2f}",
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=7.5,
            color="#1A1A1A",
        )

    # Pooled estimate diamond + 95% CI, label placed cleanly to the right of 0.14
    p_idx = len(m_sorted)
    ax2.axhline(p_idx - 0.5, color="#BDC3C7", linestyle="-", linewidth=0.8)
    pooled = h2["observed_pooled_contrast"]
    ci_lo, ci_hi = h2["ci_low"], h2["ci_high"]
    ax2.errorbar(
        pooled,
        p_idx,
        xerr=[[pooled - ci_lo], [ci_hi - pooled]],
        fmt="D",
        color="#1A1A1A",
        ecolor="#1A1A1A",
        elinewidth=1.4,
        capsize=3.5,
        markersize=6.2,
        zorder=5,
    )
    ax2.text(
        0.16,
        p_idx,
        f"{pooled:+.2f} [{ci_lo:.2f}, {ci_hi:.2f}]",
        va="center",
        ha="left",
        fontsize=7.4,
        fontweight="bold",
        color="#1A1A1A",
    )

    ax2.set_yticks(y_idx)
    ax2.set_yticklabels(y_labels, fontsize=7.9)
    ax2.set_xlim(-4.35, 3.15)
    ax2.set_xlabel(
        r"Excess Logit Contrast ($A_m - A_{\mathrm{tool}}$)"
        + "\n"
        + r"$\leftarrow$ Less AM anchoring   |   More AM anchoring $\rightarrow$"
    )
    ax2.set_title(r"B. H2: AlphaMissense Anchoring ($n_{\mathrm{H}}=7, n_{\mathrm{L}}=20$)", loc="left", pad=10)

    # --- Panel C: H3 Post-Cutoff Contamination Decay (Cohort C - C0) ---
    style_axes(ax3, "x")
    h3 = hyps["H3_primary"]
    h3_m = h3["per_model_delta"]
    h3_sorted = sorted(h3_m.keys(), key=lambda m: h3_m[m])

    h3_p_adj = hyps["holm_bonferroni"]["adjusted_p_values"]["H3"]
    y_labels3 = (
        [SHORT_NAMES[m] for m in h3_sorted]
        + [
            "Tier 0 Logistic\n(Difficulty Control)",
            "Pooled Primary\n" + rf"($p_{{\mathrm{{adj}}}} = {h3_p_adj:.3f}$)",
            "Exploratory DiD\n(95% Bootstrap CI)",
        ]
    )
    y_idx3 = np.arange(len(y_labels3))
    ax3.axvline(0.0, color="#333333", linestyle="--", linewidth=0.9, zorder=1)

    for i, m in enumerate(h3_sorted):
        v = h3_m[m]
        c = COLOR_POS if v > 0 else COLOR_NEG
        ax3.barh(i, v, height=0.58, color=c, alpha=0.88, zorder=3)
        pad = 0.005 if v >= 0 else -0.005
        ax3.text(
            v + pad,
            i,
            f"{v:+.3f}",
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=7.4,
            color="#1A1A1A",
        )

    sep_y = len(h3_sorted) - 0.5
    ax3.axhline(sep_y, color="#BDC3C7", linestyle="-", linewidth=0.8)

    t_idx = len(h3_sorted)
    td = h3["unpaired_tool_delta"]
    tlo, thi = h3["unpaired_tool_ci"]
    ax3.errorbar(
        td,
        t_idx,
        xerr=[[td - tlo], [thi - td]],
        fmt="s",
        color="#4D5656",
        ecolor="#4D5656",
        elinewidth=1.2,
        capsize=3.2,
        markersize=5.5,
        zorder=5,
    )
    ax3.text(thi + 0.006, t_idx, f"{td:+.3f}", va="center", ha="left", fontsize=7.4, color="#4D5656")

    p3_idx = len(h3_sorted) + 1
    pd3 = h3["pooled_delta"]
    ax3.scatter([pd3], [p3_idx], marker="D", color="#1A1A1A", s=40, zorder=5)
    ax3.text(
        pd3 + 0.008,
        p3_idx,
        f"{pd3:+.3f} " + rf"($p = {h3['p_value']:.3f}$)",
        va="center",
        ha="left",
        fontsize=7.4,
        fontweight="bold",
    )

    d_idx = len(h3_sorted) + 2
    did = h3["did_estimate"]
    dlo, dhi = h3["did_ci"]
    ax3.errorbar(
        did,
        d_idx,
        xerr=[[did - dlo], [dhi - did]],
        fmt="D",
        color="#7D3C98",
        ecolor="#7D3C98",
        elinewidth=1.3,
        capsize=3.2,
        markersize=5.8,
        zorder=5,
    )
    ax3.text(dhi + 0.006, d_idx, f"{did:+.3f}", va="center", ha="left", fontsize=7.4, color="#7D3C98", fontweight="bold")

    ax3.set_yticks(y_idx3)
    ax3.set_yticklabels(y_labels3, fontsize=7.8)
    ax3.set_xlim(-0.135, 0.175)
    ax3.set_xlabel(
        r"Matched Paired $\Delta\mathrm{Brier} = \mathrm{BS}(C) - \mathrm{BS}(C_0)$"
        + "\n"
        + r"$\leftarrow$ Better post-cutoff   |   Decay post-cutoff $\rightarrow$"
    )
    ax3.set_title(r"C. H3: Post-Cutoff Decay ($n = 30$ pairs)", loc="left", pad=10)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(OUT_DIR / "fig3_hypotheses_h1_h2_h3.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure4_retest_stability(data: dict[str, Any]) -> None:
    lb = {r["model_id"]: r for r in data["leaderboard"]}
    model_order = [
        "gemini-4-neon",
        "claude-opus-5-5",
        "gpt-6.2-sol",
        "Qwen/Qwen2.5-14B-Instruct",
        "google/gemma-3-27b-it",
        "Qwen/QwQ-32B",
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    ]
    model_order = list(reversed(model_order))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), sharey=True)
    y_pos = np.arange(len(model_order))

    # --- Panel A: Classification Flip Rate & Transition Breakdown ---
    style_axes(ax1, "x")
    vp, vb, pb, tot, ci_lo, ci_hi = [], [], [], [], [], []
    for mid in model_order:
        r = lb[mid]
        ret = r["retest_stability"]
        if r["tier"] == "tier2a":
            vp.append(ret["vus_pathogenic_flip_rate"] * 100)
            vb.append(ret["vus_benign_flip_rate"] * 100)
            pb.append(ret["pathogenic_benign_flip_rate"] * 100)
            t = ret["classification_flip_rate"] * 100
            lo, hi = ret["bootstrap_ci_95"]["classification_flip_rate"]
        else:
            vp.append(ret["mean_vus_pathogenic_flip_rate"] * 100)
            vb.append(ret["mean_vus_benign_flip_rate"] * 100)
            pb.append(ret["mean_pathogenic_benign_flip_rate"] * 100)
            t = ret["mean_classification_flip_rate"] * 100
            lo, hi = ret["bootstrap_ci_95"]["mean_classification_flip_rate"]
        tot.append(t)
        ci_lo.append(max(0.0, t - lo * 100))
        ci_hi.append(max(0.0, hi * 100 - t))

    vp_arr, vb_arr, pb_arr, tot_arr = map(np.array, (vp, vb, pb, tot))
    bar_h = 0.60
    ax1.barh(y_pos, vp_arr, height=bar_h, color=COLOR_UPPER, label=r"VUS $\leftrightarrow$ Pathogenic")
    ax1.barh(y_pos, vb_arr, left=vp_arr, height=bar_h, color=COLOR_LOWER, label=r"VUS $\leftrightarrow$ Benign")
    ax1.barh(y_pos, pb_arr, left=vp_arr + vb_arr, height=bar_h, color="#6C3483", label=r"Pathogenic $\leftrightarrow$ Benign")

    ax1.errorbar(
        tot_arr,
        y_pos,
        xerr=[ci_lo, ci_hi],
        fmt="none",
        ecolor="#1A1A1A",
        elinewidth=1.1,
        capsize=3.0,
        zorder=5,
    )
    for i, (t, hi_e) in enumerate(zip(tot_arr, ci_hi)):
        ax1.text(t + hi_e + 1.5, i, f"{t:.1f}%", va="center", ha="left", fontsize=7.8, color="#1A1A1A")

    ax1.axhline(3.5, color="#95A5A6", linestyle="--", linewidth=0.9)
    ax1.text(74.5, 3.65, "Tier 2A: Independent Pass 1 vs. Pass 2", ha="right", va="bottom", fontsize=7.4, style="italic", color="#566573")
    ax1.text(74.5, 3.33, "Tier 1: Pairwise across 3 seeds", ha="right", va="top", fontsize=7.4, style="italic", color="#566573")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([SHORT_NAMES[m] for m in model_order], fontsize=8.4)
    ax1.set_xlim(0, 76)
    ax1.set_xlabel("Cohort B Classification Flip Rate, % (95% Bootstrap CI)")
    ax1.set_title("A. Cohort B Classification Instability", loc="left", pad=10)
    # Place legend in open upper-right whitespace (next to short Gemini/Opus bars)
    ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=7.6)

    # --- Panel B: Probability Instability (mean |dp| and Large-Swing Rate) ---
    style_axes(ax2, "x")
    mdp, mdp_lo, mdp_hi, swing = [], [], [], []
    for mid in model_order:
        r = lb[mid]
        ret = r["retest_stability"]
        v = ret["mean_abs_prob_diff"]
        lo, hi = ret["bootstrap_ci_95"]["mean_abs_prob_diff"]
        sw = (ret["large_swing_rate"] if r["tier"] == "tier2a" else ret["mean_large_swing_rate"]) * 100
        mdp.append(v)
        mdp_lo.append(max(0.0, v - lo))
        mdp_hi.append(max(0.0, hi - v))
        swing.append(sw)

    colors_b = [TIER_STYLES[lb[m]["tier"]]["color"] for m in model_order]
    ax2.barh(y_pos, mdp, height=bar_h, color=colors_b, alpha=0.86, zorder=3)
    ax2.errorbar(
        mdp,
        y_pos,
        xerr=[mdp_lo, mdp_hi],
        fmt="none",
        ecolor="#1A1A1A",
        elinewidth=1.1,
        capsize=3.0,
        zorder=5,
    )
    for i, (v, hi_e, sw) in enumerate(zip(mdp, mdp_hi, swing)):
        ax2.text(
            v + hi_e + 0.009,
            i,
            f"{v:.3f}  (swings " + r"$\geq 0.25$" + f": {sw:.1f}%)",
            va="center",
            ha="left",
            fontsize=7.5,
            color="#1A1A1A",
        )

    ax2.axhline(3.5, color="#95A5A6", linestyle="--", linewidth=0.9)
    ax2.set_xlim(0, 0.62)
    ax2.set_xlabel(r"Mean Absolute Probability Difference, $|\Delta p|$ (95% Bootstrap CI)")
    ax2.set_title(r"B. Probability Drift & Large Swings ($|\Delta p| \geq 0.25$)", loc="left", pad=10)

    leg_b = [
        mpatches.Patch(facecolor=TIER_STYLES["tier2a"]["color"], alpha=0.86, label="Tier 2A: Frontier API (Pass 1 vs. 2)"),
        mpatches.Patch(facecolor=TIER_STYLES["tier1"]["color"], alpha=0.86, label="Tier 1: Open-Weights BF16 (3 seeds)"),
    ]
    ax2.legend(handles=leg_b, loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=7.6)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(OUT_DIR / "fig4_retest_stability.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure_paper_rc()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_results()
    figure1_calibration_vs_humility(data)
    figure2_reliability_diagrams(data)
    figure3_hypotheses(data)
    figure4_retest_stability(data)
    print(f"Generated 4 publication figures in {OUT_DIR}/")


if __name__ == "__main__":
    main()
