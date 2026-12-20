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
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import TwoSlopeNorm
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
# Fig 1: Simplified Data-to-Dispatch Architecture Diagram (Double-Column)
# ---------------------------------------------------------------------------
def plot_architecture():
    fig, ax = plt.subplots(figsize=(7.16, 2.05))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.75)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F4F6F9", ec="#2B4C7E", title_c="#1A3359"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor=fc, edgecolor=ec, linewidth=1.1,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top",
                fontsize=6.45, fontweight="bold", color=title_c, parse_math=False)
        ax.text(x + w / 2, y + h / 2 - 0.16, body, ha="center", va="center",
                fontsize=5.55, color="#222222", linespacing=1.32, parse_math=False)

    def arrow(x1, y1, x2, y2, label="", dy=0.19):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.28,head_width=0.17",
                            lw=1.0, color="#333333"),
        )
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, label,
                    ha="center", va="center", fontsize=5.7, color="#222222", parse_math=False)

    box(0.04, 0.25, 1.56, 1.85, "1. CAISO Telemetry",
        "SP15, NP15, ZP26 LMPs\n4 AS Reserve Prices\nBattery Stored Energy\n(Past 24 h & 168 h)",
        fc="#EEF3FA", ec="#2B4C7E")

    box(2.13, 0.25, 1.62, 1.85, "2. XGBoost Screening",
        "17 Causal Features\nScreens Incoming Prices\nSanitizes Flagged Feeds\nBefore Dispatch State",
        fc="#FFF5EA", ec="#B85D00", title_c="#8A4400")

    box(4.28, 0.25, 1.60, 1.85, "3. GRU-AE Scoring",
        "24-hour Block Encoding\nReconstruction Residual\nCausal Train-CDF Rank\nScores Market Patterns",
        fc="#EDF7F1", ec="#1D6F42", title_c="#145230")

    box(6.41, 0.25, 1.58, 1.85, "4. Tabular Q-Learning",
        "State: (p_z, a_flag, s_soc)\n10 x 5 x 5 = 250 States\nSelects Discharge, Idle,\nor Charge Action",
        fc="#F3EFFA", ec="#5B3A8C", title_c="#412769")

    box(8.50, 0.25, 1.46, 1.85, "5. Feasible BESS",
        "10 MW / 10 MWh Limits\nConverter & SoC Clip\nEnergy Arbitrage &\n4-Product AS Reserves",
        fc="#F7F7F7", ec="#444444", title_c="#222222")

    arrow(1.63, 1.18, 2.10, 1.18, "p_obs", dy=0.22)
    arrow(3.78, 1.18, 4.25, 1.18, "p_tilde", dy=0.22)
    arrow(5.91, 1.18, 6.38, 1.18, "a_flag", dy=0.22)
    arrow(8.02, 1.18, 8.47, 1.18, "u_t", dy=0.22)

    ax.text(5.0, 2.55,
            "Data-to-Dispatch Pipeline: XGBoost Telemetry Screening, GRU-AE Pattern Scoring, and Q-Learning Control",
            ha="center", va="top", fontsize=8.8, fontweight="bold", color="#111111", parse_math=False)

    save_fig(fig, "architecture.png")


# ---------------------------------------------------------------------------
# Fig 2: Stored Energy Trajectory (336 h Representative August 2025 Window)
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
        2, 1, figsize=(3.5, 2.75), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.45], "hspace": 0.14}
    )
    ax1.plot(hrs, p_sl, color="#222222", lw=0.95, label="SP15 LMP")
    pk_i = int(np.argmax(p_sl))
    ax1.scatter([pk_i], [p_sl[pk_i]], color="#C0392B", s=16, zorder=5)
    ax1.annotate(f"${p_sl[pk_i]:.2f}/MWh", xy=(pk_i, p_sl[pk_i]),
                 xytext=(pk_i - 88, p_sl[pk_i] - 9), fontsize=6.7, color="#C0392B",
                 arrowprops=dict(arrowstyle="->", lw=0.7, color="#C0392B"), parse_math=False)
    ax1.set_ylim(0, 124)
    ax1.set_ylabel("LMP ($/MWh)", parse_math=False)
    ax1.set_title("336 h Test Slice (Aug. 15–28, 2025) & Stored Energy", fontsize=8.3)
    ax1.grid(True, alpha=0.25, lw=0.5)

    ax2.plot(hrs, s_lp, color="#555555", lw=1.05, ls=(0, (1.2, 1.4)), alpha=0.90, zorder=2,
             label="24-hour Rolling LP")
    ax2.plot(hrs, s_unc, color="#D95F02", lw=1.35, ls=(0, (5.0, 2.2)), alpha=0.92, zorder=3,
             label="Unconditioned Q")
    ax2.plot(hrs, s_gru, color="#1F77B4", lw=1.60, ls="-", alpha=0.95, zorder=4,
             label="Q + GRU-AE")
    ax2.axhline(0.0, color="#333333", lw=0.55, ls="-.")
    ax2.axhline(10.0, color="#333333", lw=0.55, ls="-.")
    ax2.set_ylim(-0.6, 13.0)
    ax2.set_yticks([0, 2.5, 5.0, 7.5, 10.0])
    ax2.set_xlim(-2, 337)
    ax2.set_xlabel("Hour Offset (Aug. 15–28, 2025)")
    ax2.set_ylabel("Stored energy (MWh)")
    ax2.grid(True, alpha=0.25, lw=0.5)
    ax2.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.94, fontsize=6.1,
               handlelength=1.7, columnspacing=0.75)

    save_fig(fig, "clean_soc.png")


# ---------------------------------------------------------------------------
# Fig 3: Test-Window ROC Curves (Distinct Line Styles, Larger Inset & Legend)
# ---------------------------------------------------------------------------
def plot_roc_curves():
    te_df = DF[DF["datetime"] >= pd.Timestamp("2025-07-01")].reset_index(drop=True)
    y = te_df["ref_anomaly"].values

    # (col_name, display_name, color, linestyle, linewidth)
    styles = [
        ("GRU-AE", "GRU-AE", "#1F77B4", "-", 1.9),
        ("LSTM-AE", "LSTM-AE", "#2CA02C", "--", 1.55),
        ("MV-LSTM", "MV-LSTM", "#17BECF", "-.", 1.55),
        ("GNN-AE", "GNN-AE", "#9467BD", (0, (1.4, 1.1)), 1.65),
        ("iForest", "iForest", "#555555", (0, (5, 1.5, 1.2, 1.5)), 1.25),
        ("VAE", "VAE", "#D62728", (0, (3.2, 1.6)), 1.25),
        ("Diffusion", "DDPM", "#FF7F0E", ":", 1.35),
    ]

    fig, ax = plt.subplots(figsize=(3.5, 3.00))
    curves = {}
    for col, disp, c, ls, lw in styles:
        s = te_df[col].values
        fpr, tpr, _ = roc_curve(y, s)
        auc = roc_auc_score(y, s)
        curves[col] = (fpr, tpr, auc, c, ls, lw)
        ax.plot(fpr, tpr, color=c, ls=ls, lw=lw, label=f"{disp} ({auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=0.7, alpha=0.45)
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.set_title("Primary Test Window ROC (5-Seed Train-CDF Ensembles)", fontsize=8.2)
    ax.grid(True, alpha=0.25, lw=0.5)
    ax.legend(
        loc="lower right", frameon=True, framealpha=0.95,
        fontsize=6.6, handlelength=2.1, labelspacing=0.30, borderpad=0.35,
        title="Detector (AUROC)", title_fontsize=6.7,
    )

    axins = inset_axes(
        ax, width="100%", height="100%",
        bbox_to_anchor=(0.18, 0.49, 0.46, 0.41), bbox_transform=ax.transAxes,
    )
    for col, (fpr, tpr, _, c, ls, lw) in curves.items():
        axins.plot(fpr, tpr, color=c, ls=ls, lw=lw * 0.95)
    axins.set_xlim(0.0, 0.12)
    axins.set_ylim(0.50, 1.02)
    axins.set_xticks([0.0, 0.06, 0.12])
    axins.set_yticks([0.5, 0.75, 1.0])
    axins.tick_params(labelsize=6.3)
    axins.text(0.96, 0.07, r"Zoom: $\mathrm{FPR} \leq 0.12$",
               transform=axins.transAxes, ha="right", va="bottom",
               fontsize=6.4, fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#BBBBBB", alpha=0.90))
    axins.grid(True, alpha=0.28, lw=0.4)

    save_fig(fig, "roc_curves.png")


# ---------------------------------------------------------------------------
# Fig 4: Full 6,216-h Test Timeline + Event Strips + Dedicated Peak Zoom Panel
# ---------------------------------------------------------------------------
def plot_test_timeline():
    te_df = DF[DF["datetime"] >= pd.Timestamp("2025-07-01")].reset_index(drop=True)
    budget = CLEAN["detector_summary"]["GRU-AE"]["ensemble_budget"]
    scores = te_df["GRU-AE"].values
    cut = max(1, int(np.ceil(len(scores) * budget)))
    thr = np.sort(scores)[-cut]
    det_mask = scores >= thr
    ref_mask = te_df["ref_anomaly"].values == 1

    fig = plt.figure(figsize=(3.5, 3.65))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.45, 0.50, 1.18], hspace=0.52)
    ax1 = fig.add_subplot(gs[0])
    ax_strip = fig.add_subplot(gs[1], sharex=ax1)
    ax_zoom = fig.add_subplot(gs[2])

    # Top panel: Full 6,216-h price trace with compact markers
    ax1.plot(te_df["datetime"], te_df["SP15"], lw=0.45, color="#333333", alpha=0.88, label="SP15 LMP")
    ax1.scatter(te_df.loc[ref_mask, "datetime"], te_df.loc[ref_mask, "SP15"],
                color="#D62728", s=5.0, alpha=0.85, zorder=4, label=f"Ref. proxy ({int(ref_mask.sum())} h)")
    ax1.scatter(te_df.loc[det_mask, "datetime"], te_df.loc[det_mask, "SP15"],
                facecolors="none", edgecolors="#1F77B4", s=14.0, lw=0.80, zorder=5,
                label=f"GRU-AE alert ({int(det_mask.sum())} h)")
    ax1.set_ylabel("LMP ($/MWh)", parse_math=False)
    ax1.set_title("(a) Primary Test Window (6,216 h, Jul. 2025–Mar. 2026)", fontsize=8.1)
    ax1.set_ylim(-22, 132)
    ax1.set_yticks([0, 40, 80, 120])
    ax1.grid(True, alpha=0.25, lw=0.5)
    ax1.legend(loc="upper left", ncol=3, frameon=True, framealpha=0.93,
               fontsize=5.55, handlelength=1.1, columnspacing=0.6, markerscale=0.9)
    plt.setp(ax1.get_xticklabels(), visible=False)

    # Middle panel: Separate horizontal event strips (zero occlusion)
    ax_strip.eventplot(
        [mdates.date2num(te_df.loc[ref_mask, "datetime"]),
         mdates.date2num(te_df.loc[det_mask, "datetime"])],
        lineoffsets=[1.0, 0.0], linelengths=0.62, linewidths=[0.75, 1.05],
        colors=["#D62728", "#1F77B4"],
    )
    ax_strip.set_yticks([0.0, 1.0])
    ax_strip.set_yticklabels(["GRU-AE\n(32 h)", "Proxy\n(234 h)"], fontsize=6.1)
    ax_strip.set_ylim(-0.55, 1.55)
    ax_strip.xaxis_date()
    ax_strip.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax_strip.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_strip.tick_params(axis="x", labelsize=6.5)
    ax_strip.grid(True, axis="x", alpha=0.25, lw=0.5)
    ax_strip.set_title("(b) Event Strips: Statistical Proxy Flags vs. GRU-AE Alerts", fontsize=7.6, pad=2)

    # Bottom panel: Dedicated zoom on August 2025 heatwave peak
    zoom = (te_df["datetime"] >= pd.Timestamp("2025-08-20 12:00:00")) & (
        te_df["datetime"] <= pd.Timestamp("2025-08-23 18:00:00")
    )
    zdf = te_df[zoom]
    ax_zoom.plot(zdf["datetime"], zdf["SP15"], lw=0.95, color="#222222")
    zr = zdf[zdf["ref_anomaly"] == 1]
    zd = zdf[det_mask[zoom]]
    ax_zoom.scatter(zr["datetime"], zr["SP15"], color="#D62728", s=11, zorder=4, label="Ref. proxy")
    ax_zoom.scatter(zd["datetime"], zd["SP15"], facecolors="none", edgecolors="#1F77B4",
                    s=30, lw=1.0, zorder=5, label="GRU-AE alert")
    pk_idx = zdf["SP15"].idxmax()
    ax_zoom.annotate(f"${zdf.loc[pk_idx, 'SP15']:.2f}/MWh",
                     xy=(zdf.loc[pk_idx, "datetime"], zdf.loc[pk_idx, "SP15"]),
                     xytext=(pd.Timestamp("2025-08-20 16:00:00"), 101.5),
                     fontsize=6.3, color="#C0392B",
                     arrowprops=dict(arrowstyle="->", lw=0.7, color="#C0392B"), parse_math=False)
    ax_zoom.set_ylabel("LMP ($/MWh)", parse_math=False)
    ax_zoom.set_ylim(28, 120)
    ax_zoom.set_yticks([40, 75, 110])
    ax_zoom.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax_zoom.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax_zoom.tick_params(axis="x", labelsize=6.5)
    ax_zoom.grid(True, alpha=0.25, lw=0.5)
    ax_zoom.set_title("(c) Zoomed August 2025 Heatwave Peak", fontsize=7.6, pad=2)

    save_fig(fig, "test_timeline.png")


# ---------------------------------------------------------------------------
# Fig 5: Profit Comparison & Aligned Per-Detector Spread PnL / Win Rate
# ---------------------------------------------------------------------------
def plot_profit_comparison():
    fig = plt.figure(figsize=(7.16, 2.75))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.38, 1.0], wspace=0.30, hspace=0.22)
    ax1 = fig.add_subplot(gs[:, 0])
    ax2_top = fig.add_subplot(gs[0, 1])
    ax2_bot = fig.add_subplot(gs[1, 1], sharex=ax2_top)

    bm = CLEAN["benchmarks"]
    qa = CLEAN["q_ablation"]
    labels = [
        "Rolling LP\n(24-hour Causal)",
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
    is_det = [True, True, False, False, False, False, False, False, False]
    colors = ["#7F8C8D", "#95A5A6", "#5DADE2", "#52BE80", "#1F77B4", "#8E44AD", "#F39C12", "#D35400", "#C0392B"]

    y_pos = np.arange(len(labels))
    bars = ax1.barh(y_pos, [v / 1000.0 for v in vals], xerr=[e / 1000.0 for e in errs],
                    color=colors, alpha=0.90, capsize=2.5, error_kw={"lw": 0.9, "ecolor": "#222222"}, height=0.68)
    ax1.invert_yaxis()
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=6.9)
    ax1.set_xlabel("Net Energy Arbitrage Profit ($k)", parse_math=False)
    ax1.set_title("(a) Test-Window Energy Profit (RL: mean ± SD, n=5)", fontsize=8.3)
    ax1.set_xlim(0, 62.5)
    ax1.grid(True, axis="x", alpha=0.25, lw=0.5)
    for b, v, e, det in zip(bars, vals, errs, is_det):
        txt = f"${v:,.0f} (det.)" if det else f"${v:,.0f}±{e:,.0f}"
        ax1.text(b.get_width() + (e / 1000.0) + 0.6, b.get_y() + b.get_height() / 2,
                 txt, va="center", ha="left", fontsize=6.3, color="#111111", parse_math=False)

    pd_det = CLEAN["per_detector"]
    det_order = ["iForest", "GRU-AE", "LSTM-AE", "VAE", "Diffusion"]
    disp_names = ["iForest", "GRU-AE", "LSTM-AE", "VAE", "DDPM"]
    pnls = [pd_det[d]["spread_pnl"] for d in det_order]
    wins = [pd_det[d]["win_rate"] for d in det_order]
    ntrd = [pd_det[d]["n_trades"] for d in det_order]

    x = np.arange(len(det_order))
    b2 = ax2_top.bar(x, pnls, width=0.52, color="#1F77B4", alpha=0.88)
    ax2_top.set_ylabel("Spread PnL ($)", color="#1F77B4", fontsize=7.6, parse_math=False)
    ax2_top.set_ylim(0, 630)
    ax2_top.set_yticks([0, 200, 400, 600])
    ax2_top.set_title("(b) 24-hour Directional Spread PnL & Win Rate", fontsize=8.3)
    ax2_top.grid(True, axis="y", alpha=0.25, lw=0.5)
    plt.setp(ax2_top.get_xticklabels(), visible=False)
    for bar, val in zip(b2, pnls):
        ax2_top.text(bar.get_x() + bar.get_width() / 2, val + 14, f"${val:.0f}",
                     ha="center", va="bottom", fontsize=6.2, color="#154360", parse_math=False)

    b3 = ax2_bot.bar(x, wins, width=0.52, color="#2CA02C", alpha=0.85)
    ax2_bot.set_ylabel("Win Rate (%)", color="#2CA02C", fontsize=7.6)
    ax2_bot.set_ylim(0, 108)
    ax2_bot.set_yticks([0, 25, 50, 75, 100])
    ax2_bot.set_xticks(x)
    ax2_bot.set_xticklabels([f"{dn}\n({n})" for dn, n in zip(disp_names, ntrd)], fontsize=6.3)
    ax2_bot.set_xlabel("Detector Family (Number of Trades)", fontsize=7.5)
    ax2_bot.grid(True, axis="y", alpha=0.25, lw=0.5)
    for bar, val in zip(b3, wins):
        ax2_bot.text(bar.get_x() + bar.get_width() / 2, val + 2.5, f"{val:.1f}%",
                     ha="center", va="bottom", fontsize=6.1, color="#145A32")

    save_fig(fig, "profit_comparison.png")


# ---------------------------------------------------------------------------
# Fig 6: Break-Even Precision Trade-off & Per-Attack Margin (Val F1-Opt. Setting)
# ---------------------------------------------------------------------------
def plot_breakeven():
    bl = ADV["breakeven_lp"]["learned"]
    br = ADV["breakeven_lp"]["robust_z"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 2.52), gridspec_kw={"wspace": 0.42, "width_ratios": [1.18, 1.0]})

    p_grid = np.linspace(0.0, 1.0, 201)
    ev_l = p_grid * bl["saved_tp_mean"] + (1.0 - p_grid) * bl["lost_fp_mean"]
    ev_r = p_grid * br["saved_tp_mean"] + (1.0 - p_grid) * br["lost_fp_mean"]

    ax1.plot(p_grid, ev_l, color="#1F77B4", lw=1.45, label="XGBoost (val F1-opt.)")
    ax1.plot(p_grid, ev_r, color="#D62728", lw=1.30, ls="--", label="Robust-Z |z|>k")
    ax1.axhline(0.0, color="#333333", lw=0.7, ls=":")

    p_op_l = bl["prec_mean"]
    ev_op_l = p_op_l * bl["saved_tp_mean"] + (1.0 - p_op_l) * bl["lost_fp_mean"]
    p_op_r = br["prec_mean"]
    ev_op_r = p_op_r * br["saved_tp_mean"] + (1.0 - p_op_r) * br["lost_fp_mean"]

    ax1.scatter([bl["p_star_mean"]], [0.0], color="#1F77B4", marker="^", s=26, zorder=5)
    ax1.scatter([p_op_l], [ev_op_l], color="#1F77B4", s=28, zorder=6)
    ax1.scatter([p_op_r], [ev_op_r], color="#D62728", s=28, zorder=6)
    ax1.annotate(f"p*={bl['p_star_mean']:.2f}\nop={p_op_l:.2f}",
                 xy=(p_op_l, ev_op_l), xytext=(0.08, 34), fontsize=5.9, color="#1F77B4",
                 arrowprops=dict(arrowstyle="->", lw=0.6, color="#1F77B4"))
    ax1.annotate(f"op={p_op_r:.2f}\n(net loss)",
                 xy=(p_op_r, ev_op_r), xytext=(0.05, -104), fontsize=5.9, color="#D62728",
                 arrowprops=dict(arrowstyle="->", lw=0.6, color="#D62728"))

    ax1.set_xlabel("Classifier Precision (p)")
    ax1.set_ylabel("E[Net Value/Flag] ($)", parse_math=False)
    ax1.set_title("(a) Break-Even Frontier", fontsize=7.9)
    ax1.set_ylim(-290, 94)
    ax1.grid(True, alpha=0.25, lw=0.5)
    ax1.legend(loc="lower right", fontsize=5.2, frameon=True, framealpha=0.93)

    raw_l = ADV["breakeven_lp"]["raw_learned"]
    atks = ["naive", "adaptive", "sinusoidal"]
    lbls = ["Naive", "Adapt.", "Sinus."]
    p_stars = [bl["per_attack"][a]["p_star"] for a in atks]
    p_precs = [float(np.mean([r["prec"] for r in raw_l if r["attack"] == a])) for a in atks]
    x = np.arange(len(atks))
    w = 0.34
    ax2.bar(x - w / 2, p_stars, width=w, color="#95A5A6", label="Required p*")
    ax2.bar(x + w / 2, p_precs, width=w, color="#1F77B4", label="Achieved p (F1-opt.)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(lbls, fontsize=6.6)
    ax2.set_ylim(0, 1.24)
    ax2.set_ylabel("Precision")
    ax2.set_title("(b) Safety Margin", fontsize=7.9)
    ax2.grid(True, axis="y", alpha=0.25, lw=0.5)
    ax2.legend(loc="upper right", fontsize=5.15, frameon=True, framealpha=0.93)
    for i, (ps, pp) in enumerate(zip(p_stars, p_precs)):
        ax2.text(i - w / 2 - 0.02, ps + 0.02, f"{ps:.2f}", ha="center", va="bottom", fontsize=5.4)
        ax2.text(i + w / 2 + 0.02, pp + 0.02, f"{pp:.2f}", ha="center", va="bottom", fontsize=5.4, color="#154360")

    save_fig(fig, "breakeven_tradeoff.png")


# ---------------------------------------------------------------------------
# Fig 7: Cross-Attack Transfer Heatmaps (Colorbars + Zero-Centered Recovery Scale)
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

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(3.5, 2.75), gridspec_kw={"wspace": 0.16}, sharey=True
    )

    im1 = ax1.imshow(auroc_mat, cmap="YlGnBu", vmin=0.70, vmax=1.0, aspect="auto")
    ax1.set_xticks(range(3)); ax1.set_xticklabels(tgt_disp, fontsize=6.5)
    ax1.set_yticks(range(4)); ax1.set_yticklabels(src_disp, fontsize=6.6)
    ax1.set_title("(a) Transfer AUROC", fontsize=7.9)
    for i in range(4):
        for j in range(3):
            v = auroc_mat[i, j]
            ax1.text(j, i, f"{v:.3f}", ha="center", va="center",
                     fontsize=6.3, color="white" if v > 0.87 else "black",
                     fontweight="bold" if i == j else "normal")

    norm2 = TwoSlopeNorm(vmin=-40.0, vcenter=0.0, vmax=60.0)
    im2 = ax2.imshow(rec_mat, cmap="RdYlGn", norm=norm2, aspect="auto")
    ax2.set_xticks(range(3)); ax2.set_xticklabels(tgt_disp, fontsize=6.5)
    ax2.set_title("(b) LP Recovery (%)", fontsize=7.9)
    for i in range(4):
        for j in range(3):
            v = rec_mat[i, j]
            sd = std_mat[i, j]
            ax2.text(j, i, f"{v:+.1f}%\n(±{sd:.0f})", ha="center", va="center",
                     fontsize=5.5, color="white" if v < -22 or v > 48 else "black",
                     fontweight="bold" if v < 0 else "normal")

    cbar1 = fig.colorbar(im1, ax=ax1, orientation="horizontal", fraction=0.055, pad=0.14)
    cbar1.set_ticks([0.70, 0.80, 0.90, 1.00])
    cbar1.ax.tick_params(labelsize=5.8)
    cbar1.set_label("AUROC", fontsize=6.3, labelpad=1.5)

    cbar2 = fig.colorbar(im2, ax=ax2, orientation="horizontal", fraction=0.055, pad=0.14)
    cbar2.set_ticks([-40, -20, 0, 20, 40, 60])
    cbar2.ax.tick_params(labelsize=5.8)
    cbar2.set_label("LP Recovery (%)", fontsize=6.3, labelpad=1.5)

    fig.text(0.55, 1.02, "Target Attack Family (Rows: Training Source)",
             ha="center", va="top", fontsize=7.2, color="#222222")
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
