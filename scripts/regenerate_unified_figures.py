#!/usr/bin/env python3
"""
scripts/regenerate_unified_figures.py
=====================================
Generates all 7 publication-grade 600-DPI IEEE figures directly from artifacts_v3/
and writes them cleanly to BOTH figs/ and paper/ so manuscript text, tables,
and embedded figure pixels match 100%.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts_v3"
OUT_DIRS = [ROOT / "figs", ROOT / "paper"]
for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.3,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

with open(ART / "clean_results.json", "r", encoding="utf-8") as f:
    CLEAN = json.load(f)
with open(ART / "adv_results.json", "r", encoding="utf-8") as f:
    ADV = json.load(f)

DF = pd.read_pickle(ART / "scored_unified.pkl")
SOC_GRU = np.load(ART / "clean_soc_q_gru.npy")
SOC_UNCOND = np.load(ART / "clean_soc_q_uncond.npy")
SOC_LP = np.load(ART / "clean_soc_lp.npy")


def save_fig(fig: plt.Figure, filename: str):
    for d in OUT_DIRS:
        fig.savefig(d / filename, dpi=600, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {filename}")


# ---------------------------------------------------------------------------
# Fig 1: Architecture Diagram (Double-Column, Compact Height)
# ---------------------------------------------------------------------------
def plot_architecture():
    fig, ax = plt.subplots(figsize=(7.16, 2.85))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F4F6F9", ec="#2B4C7E", title_c="#1A3359"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.07",
            facecolor=fc, edgecolor=ec, linewidth=1.0,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.13, title, ha="center", va="top",
                fontsize=6.8, fontweight="bold", color=title_c, parse_math=False)
        ax.text(x + w / 2, y + h / 2 - 0.15, body, ha="center", va="center",
                fontsize=5.65, color="#222222", linespacing=1.25, parse_math=False)

    def arrow(x1, y1, x2, y2, label="", dy=0.17):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.30,head_width=0.18",
                            lw=0.95, color="#333333"),
        )
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, label,
                    ha="center", va="center", fontsize=5.8, color="#222222", parse_math=False)

    box(0.06, 1.90, 1.66, 1.55, "1. CAISO Market Data",
        "SP15 + NP15/ZP26 LMP\n& AS MCPs (27,840 h)\nTrain: 17,280 | Val: 4,344\nTest: 6,216 (Jul25-Mar26)",
        fc="#EEF3FA", ec="#2B4C7E")

    box(2.06, 1.90, 1.72, 1.55, "2. Telemetry Defense",
        "Causal Z + 12-d Features\nXGBoost Classifier\nPrecision Calib (p >= 0.99)\nBreak-even p* = 0.513\nClean overhead: 0.0%",
        fc="#FFF5EA", ec="#B85D00", title_c="#8A4400")

    box(4.12, 1.90, 1.74, 1.55, "3. Anomaly Scoring",
        "24-h DAM Block-Causal\nPrimary: GRU-AE (5-seed)\nEns AUROC = 0.978\nTest Prec = 100.0%\nLatency = 4.96 ms/blk",
        fc="#EDF7F1", ec="#1D6F42", title_c="#145230")

    box(6.20, 1.90, 1.66, 1.55, "4. Tabular Q-Agent",
        "State: (Pz, Az, SoC)\n10 x 5 x 5 = 250 states\nActions: {-1, 0, +1} Pmax\nProfit: $12,135 +/- $450\nSD -83.0% | EFCs -24.0%",
        fc="#F3EFFA", ec="#5B3A8C", title_c="#412769")

    box(8.20, 1.90, 1.74, 1.55, "5. Physical BESS",
        "10 MW/10 MWh, eta=0.80\nPCC Clip Eqs. (1)-(4)\nFee $0.50 | Deg $2.50\nCo-Opt AS Reserve LP\n$322,137 (+17% > Heur)",
        fc="#F7F7F7", ec="#444444", title_c="#222222")

    arrow(1.76, 2.68, 2.02, 2.68, "")
    arrow(3.82, 2.68, 4.08, 2.68, "p_hat")
    arrow(5.90, 2.68, 6.16, 2.68, "a_t")
    arrow(7.90, 2.68, 8.16, 2.68, "u_t")

    box(0.08, 0.14, 3.05, 1.32, "Baseline Detector Benchmarks",
        "iForest (AUROC 0.849) | VAE (0.752)\nDDPM (0.490) | LSTM-AE (0.982)\nMV-LSTM (0.980) | GNN-AE (0.967)",
        fc="#F9F9FB", ec="#7A869A", title_c="#334155")

    box(3.45, 0.14, 3.12, 1.32, "Adversarial Spoofing & Recovery",
        "3 Attacks: Naive, Adaptive, Sinusoidal\nSinusoidal Rec: +56.3% (LP) | +79.6% (Q)\nCross-Transfer: Neg. Transfer (-25.9% LP)",
        fc="#FDF2F2", ec="#A61C1C", title_c="#7F1D1D")

    box(6.88, 0.14, 3.04, 1.32, "Dispatch Policy Comparison",
        "24-h Causal LP: $48,135 | Heur: $18,130\nTabular Q+GRU: $12,135 (vs $6,930 Uncond.)\nCo-Opt LP: $391,849 | Q+GRU: $322,137",
        fc="#F4F9F9", ec="#0F766E", title_c="#115E59")

    arrow(3.01, 1.85, 3.01, 1.50, "")
    arrow(5.11, 1.85, 5.11, 1.50, "")
    arrow(7.18, 1.85, 7.18, 1.50, "")

    ax.text(5.0, 3.88,
            "Dual-Stage Causal Anomaly Detection, Telemetry Defense, and Battery Dispatch Pipeline",
            ha="center", va="top", fontsize=9.0, fontweight="bold", color="#111111", parse_math=False)

    save_fig(fig, "architecture.png")


# ---------------------------------------------------------------------------
# Fig 2: Clean SoC Trajectory (336-h Representative August 2025 Heatwave Window)
# ---------------------------------------------------------------------------
def plot_clean_soc():
    te_df = DF[DF["datetime"] >= pd.Timestamp("2025-07-01")].reset_index(drop=True)
    mask_slice = (te_df["datetime"] >= pd.Timestamp("2025-08-15 00:00:00")) & (
        te_df["datetime"] < pd.Timestamp("2025-08-29 00:00:00")
    )
    idx = np.where(mask_slice.values)[0]
    hrs = np.arange(len(idx))
    p_sl = te_df["SP15"].values[idx]
    s_gru = SOC_GRU[idx]
    s_unc = SOC_UNCOND[idx]
    s_lp = SOC_LP[idx]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(3.5, 2.55), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.4], "hspace": 0.14}
    )
    ax1.plot(hrs, p_sl, color="#222222", lw=0.95, label="SP15 LMP")
    pk_i = int(np.argmax(p_sl))
    ax1.scatter([pk_i], [p_sl[pk_i]], color="#C0392B", s=16, zorder=5)
    ax1.annotate(f"${p_sl[pk_i]:.2f}", xy=(pk_i, p_sl[pk_i]),
                 xytext=(pk_i - 62, p_sl[pk_i] - 8), fontsize=6.7, color="#C0392B",
                 arrowprops=dict(arrowstyle="->", lw=0.7, color="#C0392B"), parse_math=False)
    ax1.set_ylim(0, 124)
    ax1.set_ylabel("LMP ($/MWh)", parse_math=False)
    ax1.set_title("336-h Test Slice (Aug 15–28, 2025) & Realized SoC", fontsize=8.3)
    ax1.grid(True, alpha=0.25, lw=0.5)

    ax2.plot(hrs, s_lp, color="#7F8C8D", lw=0.9, ls=":", alpha=0.85, label="24-h Causal LP")
    ax2.plot(hrs, s_unc, color="#D35400", lw=1.0, ls="--", alpha=0.85, label="Q (Uncond.)")
    ax2.plot(hrs, s_gru, color="#1F77B4", lw=1.25, label="Q + GRU-AE")
    ax2.axhline(0.0, color="#333333", lw=0.6, ls="-.")
    ax2.axhline(10.0, color="#333333", lw=0.6, ls="-.")
    ax2.set_ylim(-0.6, 12.6)
    ax2.set_yticks([0, 2.5, 5.0, 7.5, 10.0])
    ax2.set_xlim(-2, 337)
    ax2.set_xlabel("Hour Offset (Aug 15–28, 2025)")
    ax2.set_ylabel("SoC (MWh)")
    ax2.grid(True, alpha=0.25, lw=0.5)
    ax2.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.92, fontsize=6.2,
               handlelength=1.3, columnspacing=0.75)

    save_fig(fig, "clean_soc.png")


# ---------------------------------------------------------------------------
# Fig 3: Test-Window ROC Curves (Strictly Computed from scored_unified.pkl)
# ---------------------------------------------------------------------------
def plot_roc_curves():
    te_df = DF[DF["datetime"] >= pd.Timestamp("2025-07-01")].reset_index(drop=True)
    y = te_df["ref_anomaly"].values

    styles = [
        ("LSTM-AE", "#2CA02C", "-", 1.5),
        ("MV-LSTM", "#17BECF", "-.", 1.3),
        ("GRU-AE", "#1F77B4", "-", 1.8),
        ("GNN-AE", "#9467BD", "--", 1.3),
        ("iForest", "#7F7F7F", ":", 1.3),
        ("VAE", "#D62728", "-.", 1.2),
        ("Diffusion", "#FF7F0E", ":", 1.2),
    ]

    fig, ax = plt.subplots(figsize=(3.5, 2.60))
    curves = {}
    for col, c, ls, lw in styles:
        s = te_df[col].values
        fpr, tpr, _ = roc_curve(y, s)
        auc = roc_auc_score(y, s)
        curves[col] = (fpr, tpr, auc, c, ls, lw)
        ax.plot(fpr, tpr, color=c, ls=ls, lw=lw, label=f"{col} (AUC={auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=0.7, alpha=0.5)
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.set_title("Test-Window ROC (5-Seed Train-CDF Ensembles)", fontsize=8.3)
    ax.grid(True, alpha=0.25, lw=0.5)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=5.8, handlelength=1.4, labelspacing=0.28)

    axins = inset_axes(
        ax, width="100%", height="100%",
        bbox_to_anchor=(0.24, 0.50, 0.36, 0.36), bbox_transform=ax.transAxes,
    )
    for col, (fpr, tpr, _, c, ls, lw) in curves.items():
        axins.plot(fpr, tpr, color=c, ls=ls, lw=lw * 0.85)
    axins.set_xlim(0.0, 0.12)
    axins.set_ylim(0.55, 1.02)
    axins.set_xticks([0.0, 0.06, 0.12])
    axins.set_yticks([0.6, 0.8, 1.0])
    axins.tick_params(labelsize=5.8)
    axins.set_title(r"FPR $\leq$ 0.12", fontsize=6.3, pad=2)
    axins.grid(True, alpha=0.25, lw=0.4)

    save_fig(fig, "roc_curves.png")


# ---------------------------------------------------------------------------
# Fig 4: Full 6,216-h Test Timeline + August 2025 Peak Zoom Inset
# ---------------------------------------------------------------------------
def plot_test_timeline():
    te_df = DF[DF["datetime"] >= pd.Timestamp("2025-07-01")].reset_index(drop=True)
    budget = CLEAN["detector_summary"]["GRU-AE"]["ensemble_budget"]
    scores = te_df["GRU-AE"].values
    cut = max(1, int(np.ceil(len(scores) * budget)))
    thr = np.sort(scores)[-cut]
    det_mask = scores >= thr
    ref_mask = te_df["ref_anomaly"].values == 1

    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    ax.plot(te_df["datetime"], te_df["SP15"], lw=0.55, color="#333333", alpha=0.85, label="SP15 LMP")
    ax.scatter(te_df.loc[ref_mask, "datetime"], te_df.loc[ref_mask, "SP15"],
               color="#D62728", s=9, zorder=4, label=f"Ref. anomaly ({int(ref_mask.sum())} h)")
    ax.scatter(te_df.loc[det_mask, "datetime"], te_df.loc[det_mask, "SP15"],
               facecolors="none", edgecolors="#1F77B4", s=26, lw=0.95, zorder=5,
               label=f"GRU-AE alert ({int(det_mask.sum())} h)")

    ax.set_ylabel("LMP ($/MWh)", parse_math=False)
    ax.set_title("Primary Test Window (6,216 h, Jul 2025–Mar 2026)", fontsize=8.2)
    ax.grid(True, alpha=0.25, lw=0.5)
    ax.set_ylim(-22, 168)
    ax.set_yticks([-20, 0, 25, 50, 75, 100, 125])
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.0, markerscale=0.85, labelspacing=0.25)
    fig.autofmt_xdate(rotation=22)

    axins = inset_axes(
        ax, width="100%", height="100%",
        bbox_to_anchor=(0.14, 0.67, 0.40, 0.27), bbox_transform=ax.transAxes,
    )
    zoom = (te_df["datetime"] >= pd.Timestamp("2025-08-21 00:00:00")) & (
        te_df["datetime"] <= pd.Timestamp("2025-08-23 12:00:00")
    )
    zdf = te_df[zoom]
    axins.plot(zdf["datetime"], zdf["SP15"], lw=0.85, color="#222222")
    zr = zdf[zdf["ref_anomaly"] == 1]
    zd = zdf[det_mask[zoom]]
    axins.scatter(zr["datetime"], zr["SP15"], color="#D62728", s=8, zorder=4)
    axins.scatter(zd["datetime"], zd["SP15"], facecolors="none", edgecolors="#1F77B4", s=20, lw=0.85, zorder=5)
    axins.set_title("Aug 2025 Peak ($107.43)", fontsize=6.0, pad=1.5, parse_math=False)
    axins.set_xticks([])
    axins.set_yticks([50, 100])
    axins.tick_params(axis="y", labelsize=5.5)
    axins.grid(True, alpha=0.25, lw=0.4)

    save_fig(fig, "test_timeline.png")


# ---------------------------------------------------------------------------
# Fig 5: Profit Comparison & Per-Detector Spread PnL (Double-Column)
# ---------------------------------------------------------------------------
def plot_profit_comparison():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.45), gridspec_kw={"width_ratios": [1.38, 1.0], "wspace": 0.30})

    bm = CLEAN["benchmarks"]
    qa = CLEAN["q_ablation"]
    labels = [
        "Rolling LP\n(24-h Causal)",
        "Heuristic\n(Bands)",
        "Q + iForest",
        "Q + LSTM-AE",
        "Q + GRU-AE\n(Proposed)",
        "Q + GNN-AE",
        "Q + Vol.",
        "Q Uncond.",
        "DQN\n(No Sig.)",
    ]
    vals = [
        bm["rolling_lp_24h"]["test"],
        bm["heuristic_no_sig"]["test"],
        qa["+ iForest"]["test_mean"],
        qa["+ LSTM-AE"]["test_mean"],
        qa["+ GRU-AE"]["test_mean"],
        qa["+ GNN-AE"]["test_mean"],
        qa["+ Rolling Vol."]["test_mean"],
        qa["Unconditioned"]["test_mean"],
        bm["dqn_no_sig"]["test_mean"],
    ]
    errs = [
        0.0, 0.0,
        qa["+ iForest"]["test_std"],
        qa["+ LSTM-AE"]["test_std"],
        qa["+ GRU-AE"]["test_std"],
        qa["+ GNN-AE"]["test_std"],
        qa["+ Rolling Vol."]["test_std"],
        qa["Unconditioned"]["test_std"],
        bm["dqn_no_sig"]["test_std"],
    ]
    colors = ["#7F8C8D", "#95A5A6", "#5DADE2", "#52BE80", "#1F77B4", "#8E44AD", "#F39C12", "#D35400", "#C0392B"]

    y_pos = np.arange(len(labels))
    bars = ax1.barh(y_pos, [v / 1000.0 for v in vals], xerr=[e / 1000.0 for e in errs],
                    color=colors, alpha=0.90, capsize=2.5, error_kw={"lw": 0.9, "ecolor": "#222222"}, height=0.68)
    ax1.invert_yaxis()
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=7.0)
    ax1.set_xlabel("Net Energy Arbitrage Profit ($k)", parse_math=False)
    ax1.set_title("(a) Test-Window Energy Profit (Mean ± SD, n=5)", fontsize=8.4)
    ax1.set_xlim(0, 60.5)
    ax1.grid(True, axis="x", alpha=0.25, lw=0.5)
    for b, v, e in zip(bars, vals, errs):
        txt = f"${v:,.0f}" if e == 0 else f"${v:,.0f}±{e:,.0f}"
        ax1.text(b.get_width() + (e / 1000.0) + 0.6, b.get_y() + b.get_height() / 2,
                 txt, va="center", ha="left", fontsize=6.4, color="#111111", parse_math=False)

    pd_det = CLEAN["per_detector"]
    det_order = ["iForest", "GRU-AE", "LSTM-AE", "VAE", "Diffusion"]
    disp_names = ["iForest", "GRU-AE", "LSTM-\nAE", "VAE", "Diffu-\nsion"]
    pnls = [pd_det[d]["spread_pnl"] for d in det_order]
    wins = [pd_det[d]["win_rate"] for d in det_order]
    ntrd = [pd_det[d]["n_trades"] for d in det_order]

    x = np.arange(len(det_order))
    b2 = ax2.bar(x - 0.19, pnls, width=0.33, color="#1F77B4", alpha=0.88)
    ax2_r = ax2.twinx()
    b3 = ax2_r.bar(x + 0.19, wins, width=0.33, color="#2CA02C", alpha=0.82)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{dn}\n({n})" for dn, n in zip(disp_names, ntrd)], fontsize=6.4)
    ax2.set_ylabel("Cumulative Spread PnL ($)", color="#1F77B4", parse_math=False)
    ax2_r.set_ylabel("Directional Win Rate (%)", color="#2CA02C")
    ax2.set_ylim(0, 620)
    ax2_r.set_ylim(0, 108)
    ax2.set_title("(b) Per-Detector Spread PnL & Win Rate", fontsize=8.4)
    ax2.grid(True, axis="y", alpha=0.25, lw=0.5)
    for bar, val in zip(b2, pnls):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 12, f"${val:.0f}", ha="center", va="bottom",
                 fontsize=6.1, color="#154360", parse_math=False)
    for bar, val in zip(b3, wins):
        ax2_r.text(bar.get_x() + bar.get_width() / 2 + 0.04, val + 2.2, f"{val:.1f}%", ha="center", va="bottom",
                   fontsize=5.8, color="#145A32")

    save_fig(fig, "profit_comparison.png")


# ---------------------------------------------------------------------------
# Fig 6: Break-Even Precision Trade-off & Per-Attack Margin
# ---------------------------------------------------------------------------
def plot_breakeven():
    bl = ADV["breakeven_lp"]["learned"]
    br = ADV["breakeven_lp"]["robust_z"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 2.38), gridspec_kw={"wspace": 0.42, "width_ratios": [1.18, 1.0]})

    p_grid = np.linspace(0.0, 1.0, 201)
    ev_l = p_grid * bl["saved_tp_mean"] + (1.0 - p_grid) * bl["lost_fp_mean"]
    ev_r = p_grid * br["saved_tp_mean"] + (1.0 - p_grid) * br["lost_fp_mean"]

    ax1.plot(p_grid, ev_l, color="#1F77B4", lw=1.4, label="XGBoost Filter")
    ax1.plot(p_grid, ev_r, color="#D62728", lw=1.3, ls="--", label="Robust-Z |z|>k")
    ax1.axhline(0.0, color="#333333", lw=0.7, ls=":")

    p_op_l = bl["prec_mean"]
    ev_op_l = p_op_l * bl["saved_tp_mean"] + (1.0 - p_op_l) * bl["lost_fp_mean"]
    p_op_r = br["prec_mean"]
    ev_op_r = p_op_r * br["saved_tp_mean"] + (1.0 - p_op_r) * br["lost_fp_mean"]

    ax1.scatter([bl["p_star_mean"]], [0.0], color="#1F77B4", marker="^", s=26, zorder=5)
    ax1.scatter([p_op_l], [ev_op_l], color="#1F77B4", s=28, zorder=6)
    ax1.scatter([p_op_r], [ev_op_r], color="#D62728", s=28, zorder=6)
    ax1.annotate(f"p*={bl['p_star_mean']:.2f}\nop={p_op_l:.2f}",
                 xy=(p_op_l, ev_op_l), xytext=(0.12, 32), fontsize=5.9, color="#1F77B4",
                 arrowprops=dict(arrowstyle="->", lw=0.6, color="#1F77B4"))
    ax1.annotate(f"op={p_op_r:.2f}\n(net loss)",
                 xy=(p_op_r, ev_op_r), xytext=(0.06, -98), fontsize=5.9, color="#D62728",
                 arrowprops=dict(arrowstyle="->", lw=0.6, color="#D62728"))

    ax1.set_xlabel("Classifier Precision (p)")
    ax1.set_ylabel("E[Net Value/Flag] ($)", parse_math=False)
    ax1.set_title("(a) Break-Even Frontier", fontsize=7.9)
    ax1.set_ylim(-290, 92)
    ax1.grid(True, alpha=0.25, lw=0.5)
    ax1.legend(loc="lower right", fontsize=5.5, frameon=True, framealpha=0.92)

    raw_l = ADV["breakeven_lp"]["raw_learned"]
    atks = ["naive", "adaptive", "sinusoidal"]
    lbls = ["Naive", "Adapt.", "Sinus."]
    p_stars = [bl["per_attack"][a]["p_star"] for a in atks]
    p_precs = [float(np.mean([r["prec"] for r in raw_l if r["attack"] == a])) for a in atks]
    x = np.arange(len(atks))
    w = 0.34
    ax2.bar(x - w / 2, p_stars, width=w, color="#95A5A6", label="Required p*")
    ax2.bar(x + w / 2, p_precs, width=w, color="#1F77B4", label="Achieved p")
    ax2.set_xticks(x)
    ax2.set_xticklabels(lbls, fontsize=6.6)
    ax2.set_ylim(0, 1.18)
    ax2.set_ylabel("Precision")
    ax2.set_title("(b) Safety Margin", fontsize=7.9)
    ax2.grid(True, axis="y", alpha=0.25, lw=0.5)
    ax2.legend(loc="upper right", fontsize=5.5, frameon=True, framealpha=0.92)
    for i, (ps, pp) in enumerate(zip(p_stars, p_precs)):
        ax2.text(i - w / 2, ps + 0.02, f"{ps:.2f}", ha="center", va="bottom", fontsize=5.5)
        ax2.text(i + w / 2, pp + 0.02, f"{pp:.2f}", ha="center", va="bottom", fontsize=5.5, color="#154360")

    save_fig(fig, "breakeven_tradeoff.png")


# ---------------------------------------------------------------------------
# Fig 7: Cross-Attack Transfer Heatmaps (AUROC & Rolling LP Recovery)
# ---------------------------------------------------------------------------
def plot_transfer_heatmap():
    rows = ADV["transfer"]
    sources = ["naive", "adaptive", "sinusoidal", "leave-one-out"]
    src_disp = ["Naive", "Adaptive", "Sinusoidal", "Leave-1-Out"]
    targets = ["naive", "adaptive", "sinusoidal"]
    tgt_disp = ["Naive", "Adapt.", "Sinus."]

    def lookup(src, tgt, key):
        for r in rows:
            s = "leave-one-out" if "+" in r["source"] else r["source"]
            if s == src and r["target"] == tgt:
                return r[key]
        raise KeyError((src, tgt, key))

    auroc_mat = np.array([[lookup(s, t, "auroc_mean") for t in targets] for s in sources])
    rec_mat = np.array([[lookup(s, t, "lp_rec_mean") for t in targets] for s in sources])
    std_mat = np.array([[lookup(s, t, "lp_rec_std") for t in targets] for s in sources])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 2.28), gridspec_kw={"wspace": 0.14}, sharey=True)

    ax1.imshow(auroc_mat, cmap="YlGnBu", vmin=0.70, vmax=1.0, aspect="auto")
    ax1.set_xticks(range(3)); ax1.set_xticklabels(tgt_disp, fontsize=6.6)
    ax1.set_yticks(range(4)); ax1.set_yticklabels(src_disp, fontsize=6.7)
    ax1.set_title("(a) Transfer AUROC", fontsize=7.9)
    for i in range(4):
        for j in range(3):
            v = auroc_mat[i, j]
            ax1.text(j, i, f"{v:.3f}", ha="center", va="center",
                     fontsize=6.4, color="white" if v > 0.87 else "black", fontweight="bold" if i == j else "normal")

    ax2.imshow(rec_mat, cmap="RdYlGn", vmin=-40.0, vmax=65.0, aspect="auto")
    ax2.set_xticks(range(3)); ax2.set_xticklabels(tgt_disp, fontsize=6.6)
    ax2.set_title("(b) LP Recovery (%)", fontsize=7.9)
    for i in range(4):
        for j in range(3):
            v = rec_mat[i, j]
            sd = std_mat[i, j]
            ax2.text(j, i, f"{v:+.1f}%\n(±{sd:.0f})", ha="center", va="center",
                     fontsize=5.6, color="white" if v < -20 or v > 50 else "black", fontweight="bold" if v < 0 else "normal")

    fig.text(0.54, -0.02, "Target Attack Family (Rows: Training Source)", ha="center", fontsize=7.3)
    save_fig(fig, "transfer_heatmap.png")


if __name__ == "__main__":
    plot_architecture()
    plot_clean_soc()
    plot_roc_curves()
    plot_test_timeline()
    plot_profit_comparison()
    plot_breakeven()
    plot_transfer_heatmap()
    print("All 7 figures regenerated cleanly into figs/ and paper/ at 600 DPI.")

