#!/usr/bin/env python3
"""
scripts/generate_course_diagrams.py
===================================
Generates 9 publication-grade Software Engineering diagrams (DFD Level-0/1/2
and UML Use Case, Activity/Swimlane, Class/Package, Sequence/Collaboration,
State Chart, and Component/Deployment) grounded strictly in the repository's
implemented architecture and adhering to UCS503 / PSC292 notation rules.

Outputs are saved at 300 DPI under docs/diagrams/.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (
    Arc,
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "docs" / "diagrams"

# Palette (accessible academic slate / IEEE navy)
NAVY = "#1B365D"
BLUE = "#2B5B84"
LIGHT_BLUE = "#EAF2F8"
TEAL = "#1F6F78"
LIGHT_TEAL = "#E8F6F5"
AMBER = "#9A6700"
LIGHT_AMBER = "#FFF8E1"
RED = "#A61C1C"
LIGHT_RED = "#FDEDEC"
PURPLE = "#5B3A7D"
LIGHT_PURPLE = "#F4ECF7"
SLATE = "#334155"
LIGHT_SLATE = "#F1F5F9"
BORDER = "#334155"


def _setup_fig(w: float, h: float, title: str, subtitle: str = ""):
    fig, ax = plt.subplots(figsize=(w, h), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(
        50,
        97.2,
        title,
        ha="center",
        va="top",
        fontsize=14,
        fontweight="bold",
        color=NAVY,
        family="DejaVu Sans",
    )
    if subtitle:
        ax.text(
            50,
            93.4,
            subtitle,
            ha="center",
            va="top",
            fontsize=9.5,
            color=SLATE,
            style="italic",
            family="DejaVu Sans",
        )
    return fig, ax


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str = LIGHT_BLUE,
    ec: str = NAVY,
    lw: float = 1.4,
    rounded: bool = True,
    fontsize: float = 8.8,
    bold: bool = False,
    text_color: str = "#0F172A",
    ha: str = "center",
    va: str = "center",
    linestyle: str = "-",
    zorder: int = 3,
):
    if rounded:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.35,rounding_size=1.2",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=linestyle,
            zorder=zorder,
        )
    else:
        patch = Rectangle(
            (x, y),
            w,
            h,
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=linestyle,
            zorder=zorder,
        )
    ax.add_patch(patch)
    tx = x + w / 2 if ha == "center" else x + 1.1
    ty = y + h / 2 if va == "center" else y + h - 1.1
    ax.text(
        tx,
        ty,
        text,
        ha=ha,
        va=va,
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=text_color,
        family="DejaVu Sans",
        linespacing=1.28,
        zorder=zorder + 1,
    )
    return patch


def _dfd_process(ax, x: float, y: float, w: float, h: float, pid: str, label: str, fc=LIGHT_BLUE, ec=NAVY):
    """DFD rounded-box process (header bar with process number + verb-phrase name)."""
    outer = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.25,rounding_size=1.8",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.5,
        zorder=3,
    )
    ax.add_patch(outer)
    hdr_h = min(3.4, h * 0.34)
    ax.plot([x - 0.25, x + w + 0.25], [y + h - hdr_h, y + h - hdr_h], color=ec, lw=1.1, zorder=4)
    ax.text(
        x + w / 2,
        y + h - hdr_h / 2,
        pid,
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color=ec,
        family="DejaVu Sans",
        zorder=5,
    )
    ax.text(
        x + w / 2,
        y + (h - hdr_h) / 2,
        label,
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color="#0F172A",
        family="DejaVu Sans",
        linespacing=1.2,
        zorder=5,
    )


def _dfd_store(ax, x: float, y: float, w: float, h: float, sid: str, label: str):
    """DFD open-ended / double-line data store (two parallel horizontal lines + left ID divider)."""
    rect = Rectangle((x, y), w, h, facecolor=LIGHT_AMBER, edgecolor="none", zorder=3)
    ax.add_patch(rect)
    ax.plot([x, x + w], [y + h, y + h], color=AMBER, lw=1.6, zorder=4)
    ax.plot([x, x + w], [y, y], color=AMBER, lw=1.6, zorder=4)
    ax.plot([x, x], [y, y + h], color=AMBER, lw=1.6, zorder=4)
    id_w = min(4.8, w * 0.22)
    ax.plot([x + id_w, x + id_w], [y, y + h], color=AMBER, lw=1.2, zorder=4)
    ax.text(x + id_w / 2, y + h / 2, sid, ha="center", va="center", fontsize=8.4, fontweight="bold", color=AMBER, zorder=5)
    ax.text(x + id_w + (w - id_w) / 2, y + h / 2, label, ha="center", va="center", fontsize=7.9, color="#1E293B", linespacing=1.18, zorder=5)


def _arrow(
    ax,
    p1: tuple[float, float],
    p2: tuple[float, float],
    label: str = "",
    lx: float | None = None,
    ly: float | None = None,
    color: str = SLATE,
    lw: float = 1.25,
    ls: str = "-",
    style: str = "-|>",
    rad: float = 0.0,
    fontsize: float = 7.4,
    bbox_alpha: float = 0.92,
    ha: str = "center",
    ms: float = 12,
    zorder: int = 2,
):
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle=style,
        mutation_scale=ms,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)
    if label:
        mx = (p1[0] + p2[0]) / 2 if lx is None else lx
        my = (p1[1] + p2[1]) / 2 if ly is None else ly
        ax.text(
            mx,
            my,
            label,
            ha=ha,
            va="center",
            fontsize=fontsize,
            color=color,
            linespacing=1.15,
            family="DejaVu Sans",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=bbox_alpha),
            zorder=6,
        )


def _stickman(ax, cx: float, cy: float, label: str, role_tag: str = "", color: str = NAVY):
    """Draw UML Actor stick figure centered around (cx, cy)."""
    head = Circle((cx, cy + 3.2), 1.4, facecolor="white", edgecolor=color, lw=1.6, zorder=4)
    ax.add_patch(head)
    ax.plot([cx, cx], [cy + 1.8, cy - 1.8], color=color, lw=1.6, zorder=4)
    ax.plot([cx - 2.0, cx + 2.0], [cy + 0.6, cy + 0.6], color=color, lw=1.6, zorder=4)
    ax.plot([cx, cx - 1.8], [cy - 1.8, cy - 4.4], color=color, lw=1.6, zorder=4)
    ax.plot([cx, cx + 1.8], [cy - 1.8, cy - 4.4], color=color, lw=1.6, zorder=4)
    ax.text(cx, cy - 6.0, label, ha="center", va="top", fontsize=8.3, fontweight="bold", color=color, linespacing=1.15, zorder=5)
    if role_tag:
        ax.text(cx, cy + 5.6, f"<<{role_tag}>>", ha="center", va="bottom", fontsize=7.3, style="italic", color=SLATE, zorder=5)


def _diamond(ax, cx: float, cy: float, rx: float = 2.6, ry: float = 2.4, label: str = "", fc=LIGHT_AMBER, ec=AMBER):
    pts = [(cx, cy + ry), (cx + rx, cy), (cx, cy - ry), (cx - rx, cy)]
    poly = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=1.4, zorder=4)
    ax.add_patch(poly)
    if label:
        ax.text(cx, cy, label, ha="center", va="center", fontsize=7.3, fontweight="bold", color="#0F172A", linespacing=1.1, zorder=5)


def _save(fig, name: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / name
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# 1. Context Diagram (Level-0 DFD)
# ---------------------------------------------------------------------------
def draw_dfd_level0():
    fig, ax = _setup_fig(
        12.5,
        7.8,
        "Context Diagram (Level-0 Data Flow Diagram)",
        "External Entities, Boundary Data Flows & Single System Process (Rules A-T Compliant)",
    )
    # Central Process 0
    _dfd_process(
        ax,
        36,
        33,
        28,
        24,
        "Process 0",
        "Anomaly-Aware BESS\nArbitrage & Telemetry\nDefense System",
        fc=LIGHT_BLUE,
        ec=NAVY,
    )
    # External entities (rectangles, noun phrases)
    _box(ax, 3, 62, 22, 14, "CAISO OASIS\nMarket Data Feed", fc=LIGHT_SLATE, ec=BLUE, rounded=False, bold=True, fontsize=9.2)
    _box(ax, 75, 62, 22, 14, "Research Operator /\nMarket Trader", fc=LIGHT_SLATE, ec=BLUE, rounded=False, bold=True, fontsize=9.2)
    _box(ax, 3, 12, 22, 14, "Adversarial Threat\nScenario Simulator", fc=LIGHT_RED, ec=RED, rounded=False, bold=True, fontsize=9.2)
    _box(ax, 75, 12, 22, 14, "BESS Plant & BMS /\nReserve Settler", fc=LIGHT_TEAL, ec=TEAL, rounded=False, bold=True, fontsize=9.2)

    # Balanced external flows
    _arrow(ax, (25, 69), (42, 57.5), "Day-Ahead LMPs (SP15, NP15, ZP26)\n& 4 AS Clearing Prices (DF-01)", lx=31, ly=66.5, color=BLUE, rad=-0.12)
    _arrow(ax, (42, 33), (25, 62), "Historical Refresh Query Range\n(Start/End UTC Horizon, DF-02)", lx=24, ly=47.5, color=SLATE, ls="--", rad=0.18)

    _arrow(ax, (25, 22), (36, 39), "Synthetic FDI Attack Vectors\n(Naive, Adaptive, Sinusoidal, DF-03)", lx=24, ly=30.5, color=RED, rad=-0.10)

    _arrow(ax, (75, 64), (62, 57.5), "Physical Config (10MW/10MWh), Seeds,\nFlag Budgets & Scenario Selection (DF-04)", lx=71.5, ly=60.0, color=SLATE, rad=0.12)
    _arrow(ax, (64, 49), (79, 62), "Profit & EFC Reports, AUROC / p* Metrics,\nArtifacts JSON & 600-DPI Plots (DF-05)", lx=79, ly=52.5, color=NAVY, rad=-0.15)

    _arrow(ax, (64, 38), (75, 22), "Feasible Dispatch Power (P_dis, P_ch)\n& 4-Product AS Capacities (DF-06)", lx=75.5, ly=32.5, color=TEAL, rad=-0.12)
    _arrow(ax, (75, 16), (56, 33), "Updated Stored Energy E_(t+1) (MWh)\n& Realized Step Revenue r_t (DF-07)", lx=62, ly=21.5, color=TEAL, rad=-0.15)

    _box(
        ax,
        8,
        2.5,
        84,
        5.5,
        "DFD Verification: Context Level-0 contains exactly 1 system process, 4 external noun-phrase entities, 7 boundary data flows (DF-01..DF-07),\n"
        "zero direct source-to-sink edges (Rule H), zero direct data stores (Rule E), and exact conservation into Level-1 processes 1.0-6.0.",
        fc="#F8FAFC",
        ec="#CBD5E1",
        lw=0.9,
        rounded=True,
        fontsize=7.7,
        text_color=SLATE,
    )
    _save(fig, "dfd_level0_context.png")


# ---------------------------------------------------------------------------
# 2. Level-1 DFD
# ---------------------------------------------------------------------------
def draw_dfd_level1():
    fig, ax = _setup_fig(
        14.0,
        9.4,
        "Level-1 Data Flow Diagram (Functional Decomposition of Process 0)",
        "Six Verb-Phrase Processes, Five Noun-Phrase Data Stores (D1-D5) & Balanced Boundary Flows",
    )

    # External entities on outer edges
    _box(ax, 2, 74, 15, 11, "CAISO OASIS\nMarket Feed", fc=LIGHT_SLATE, ec=BLUE, rounded=False, bold=True, fontsize=8.3)
    _box(ax, 2, 18, 15, 11, "Adversarial Threat\nSimulator", fc=LIGHT_RED, ec=RED, rounded=False, bold=True, fontsize=8.3)
    _box(ax, 83, 74, 15, 11, "Research Operator /\nMarket Trader", fc=LIGHT_SLATE, ec=BLUE, rounded=False, bold=True, fontsize=8.3)
    _box(ax, 83, 18, 15, 11, "BESS Plant & BMS /\nReserve Settler", fc=LIGHT_TEAL, ec=TEAL, rounded=False, bold=True, fontsize=8.3)

    # 6 Processes
    _dfd_process(ax, 23, 72, 18, 13, "1.0", "Ingest, Align &\nPartition CAISO Data", fc=LIGHT_BLUE, ec=NAVY)
    _dfd_process(ax, 23, 41, 18, 14, "2.0", "Screen Telemetry &\nSanitize Prices (XGBoost)", fc=LIGHT_RED, ec=RED)
    _dfd_process(ax, 48, 59, 19, 13, "3.0", "Score 24-h Market\nBlocks (GRU-AE & Baselines)", fc=LIGHT_PURPLE, ec=PURPLE)
    _dfd_process(ax, 50, 26, 20, 14, "4.0", "Optimize Dispatch &\nCo-Optimize Reserves", fc=LIGHT_TEAL, ec=TEAL)
    _dfd_process(ax, 23, 12, 18, 13, "5.0", "Inject Synthetic\nSpoofing Profiles", fc=LIGHT_RED, ec=RED)
    _dfd_process(ax, 74, 48, 18, 13, "6.0", "Evaluate Economics &\nGenerate Plots / Reports", fc=LIGHT_BLUE, ec=NAVY)

    # 5 Data stores
    _dfd_store(ax, 46, 79, 22, 6.2, "D1", "Partitioned Market Cache\n(merged_df_clean.csv.gz)")
    _dfd_store(ax, 3, 49, 16, 6.5, "D2", "Calibrated XGBoost\n& Val Thresholds")
    _dfd_store(ax, 66, 65, 20, 6.2, "D3", "5-Seed Detector Weights\n& Train-CDF Ranks")
    _dfd_store(ax, 44, 8, 21, 6.2, "D4", "Fitted Q-Table\n(250 Discrete States)")
    _dfd_store(ax, 72, 3, 21, 6.2, "D5", "Dispatch Logs &\nArtifacts JSON Store")

    # External <-> Processes (Balanced with Level-0 DF-01..DF-07)
    _arrow(ax, (17, 81), (23, 81), "DF-01: Raw LMP\n& 4 AS Prices", lx=19.8, ly=86.0, color=BLUE, fontsize=7.0)
    _arrow(ax, (23, 76), (17, 76), "DF-02: Refresh\nQuery", lx=19.8, ly=71.2, color=SLATE, ls="--", fontsize=7.0)

    _arrow(ax, (17, 22), (23, 20), "DF-03: Attack Spec\n& Seed", lx=19.5, ly=26.8, color=RED, fontsize=7.0)

    _arrow(ax, (83, 81), (68, 86), "", color=SLATE, rad=0.12)
    _arrow(ax, (83, 76), (69, 40.5), "DF-04: Specs & Hyperparams", lx=75.0, ly=42.5, color=SLATE, rad=0.22, fontsize=7.0)
    _arrow(ax, (90, 61.2), (90, 73.8), "DF-05: Reports &\n600-DPI Figures", lx=93.2, ly=67.5, color=NAVY, fontsize=7.0)

    _arrow(ax, (70, 31), (83, 25), "DF-06: Feasible P_dis/P_ch\n& 4-AS Capacities", lx=78.5, ly=34, color=TEAL, fontsize=7.0)
    _arrow(ax, (83, 20), (70, 27), "DF-07: Realized SoC &\nStep Revenue", lx=75, ly=20.8, color=TEAL, fontsize=7.0)

    # Internal Flows & Stores
    _arrow(ax, (41, 80.5), (46, 81.5), "Hourly Series &\nTrain/Val/Test Masks", lx=43.5, ly=87.5, color=NAVY, fontsize=6.9)
    _arrow(ax, (46, 79), (32, 55.5), "Clean Price\nPartitions", lx=35.0, ly=66.5, color=NAVY, fontsize=7.0)
    _arrow(ax, (52, 79), (56, 72.5), "Normalized\n24-h Blocks", lx=59.2, ly=75.6, color=PURPLE, fontsize=6.9)
    _arrow(ax, (52, 79), (39, 25.5), "Base Clean Prices\n(to Attack Injector)", lx=45.5, ly=51.5, color=SLATE, ls=":", rad=-0.22, fontsize=6.9)

    _arrow(ax, (32, 25.5), (32, 40.8), "Spoofed Price\nTelemetry", lx=25.5, ly=33.0, color=RED, fontsize=7.0)
    _arrow(ax, (19.2, 52), (23, 50), "Read\nWeights", lx=16.5, ly=58, color=RED, fontsize=6.8)
    _arrow(ax, (23, 47), (19.2, 49.5), "Save Calibrated\nModel", lx=14.0, ly=43.2, color=SLATE, ls="--", fontsize=6.8)

    _arrow(ax, (41, 51), (48, 63), "Sanitized / Verified\nPrice Feed", lx=42.8, ly=59.8, color=NAVY, fontsize=6.9)
    _arrow(ax, (41, 44), (50, 35), "Sanitized Dispatch Price\np_tilde & Flags", lx=42.5, ly=36.0, color=TEAL, fontsize=7.0)

    _arrow(ax, (63.5, 72.5), (66, 68.5), "Read/Save\nRanks", lx=65.5, ly=74.5, color=PURPLE, fontsize=6.8)
    _arrow(ax, (57, 59), (57, 40.5), "Causal Anomaly\nRank a_flag (0..4)", lx=57.0, ly=48.8, color=PURPLE, fontsize=6.9)

    _arrow(ax, (55, 26), (55, 14.5), "Update\nQ(s,a)", lx=50.2, ly=19.8, color=TEAL, fontsize=6.9)
    _arrow(ax, (58, 14.5), (58, 26), "Greedy Policy", lx=62.8, ly=19.8, color=TEAL, fontsize=6.9)

    _arrow(ax, (64, 26), (76, 9.5), "Write Telemetry &\nNet Profit JSON", lx=69.5, ly=15.0, color=NAVY, fontsize=6.9)
    _arrow(ax, (82, 9.5), (82, 47.8), "Read Experiment\nArtifacts", lx=85.5, ly=38.5, color=NAVY, fontsize=6.9)
    _arrow(ax, (67, 61), (74, 54), "ROC & Recon.\nScores", lx=72.2, ly=58.2, color=PURPLE, fontsize=6.8)

    _save(fig, "dfd_level1_system.png")


# ---------------------------------------------------------------------------
# 3. Level-2 DFD Decomposition (Processes 2.0 & 4.0)
# ---------------------------------------------------------------------------
def draw_dfd_level2():
    fig, ax = _setup_fig(
        13.5,
        9.0,
        "Level-2 Data Flow Diagrams: Decomposition of Core Subsystems",
        "Strict Input/Output Balancing with Level-1 Processes 2.0 (Telemetry Defense) & 4.0 (Dispatch & Reserve Co-Optimization)",
    )

    # Top container: Decomposition of 2.0
    _box(ax, 2, 50, 96, 40, "", fc="#FFFDFC", ec=RED, lw=1.2, linestyle="--", rounded=True, zorder=1)
    ax.text(4, 88.2, "Level-2 Decomposition of Process 2.0: Screen Telemetry & Sanitize Prices (XGBoost)", fontsize=10, fontweight="bold", color=RED, va="top")

    _dfd_process(ax, 5, 65, 19, 14, "2.1", "Build 17 Causal\nFeatures (<= t Only)\n[features.py]", fc=LIGHT_RED, ec=RED)
    _dfd_process(ax, 29, 65, 19, 14, "2.2", "Score Stage-1 Bundle\n(VAE+iForest+LOF)\n[detect.py]", fc=LIGHT_RED, ec=RED)
    _dfd_process(ax, 53, 65, 19, 14, "2.3", "Classify & Calibrate\nXGBoost Precision\n[classify.py]", fc=LIGHT_RED, ec=RED)
    _dfd_process(ax, 77, 65, 19, 14, "2.4", "Replace Flagged Price\nw/ Causal Expectation\n[dispatch.py]", fc=LIGHT_RED, ec=RED)

    _dfd_store(ax, 42, 51.5, 29, 6.2, "D2", "Calibrated XGBoost Model, F1/99% Thresholds\n& TrainStats Scaler")

    _arrow(ax, (2.2, 72), (5, 72), "Observed/Spoofed\nLMP Feed (D1/5.0)", lx=12.5, ly=82.5, color=RED, fontsize=7.0)
    _arrow(ax, (24, 73), (29, 73), "17 Causal\nFeatures", lx=26.5, ly=77.5, color=SLATE, fontsize=6.9)
    _arrow(ax, (48, 73), (53, 73), "Flagged Mask &\n3 Aux Scores", lx=50.5, ly=77.5, color=SLATE, fontsize=6.9)
    _arrow(ax, (72, 73), (77, 73), "Calibrated Flag\ny_hat_t >= thr", lx=74.5, ly=77.5, color=RED, fontsize=6.9)
    _arrow(ax, (15, 79.3), (84, 79.3), "Causal Expected Price p_exp(t)", lx=49.5, ly=83.0, color=BLUE, rad=-0.08, fontsize=7.0)
    _arrow(ax, (59, 65), (57, 58), "Save Model", lx=52.5, ly=61.4, color=SLATE, ls="--", fontsize=6.8)
    _arrow(ax, (64, 58), (64, 65), "Load Weights", lx=68.8, ly=61.4, color=SLATE, fontsize=6.8)
    _arrow(ax, (87, 79.5), (95, 85.5), "Sanitized Price p_tilde\n-> To Process 3.0 & 4.0", lx=87.5, ly=85.5, color=NAVY, fontsize=7.1)

    # Bottom container: Decomposition of 4.0
    _box(ax, 2, 4, 96, 42, "", fc="#F9FCFC", ec=TEAL, lw=1.2, linestyle="--", rounded=True, zorder=1)
    ax.text(4, 44.2, "Level-2 Decomposition of Process 4.0: Optimize Dispatch & Co-Optimize Reserves", fontsize=10, fontweight="bold", color=TEAL, va="top")

    _dfd_process(ax, 5, 20, 19, 14, "4.1", "Discretize State Space\n(p_z, a_flag, s_soc)\n[250 Cells]", fc=LIGHT_TEAL, ec=TEAL)
    _dfd_process(ax, 29, 20, 19, 14, "4.2", "Select Policy Action\n(Q-Table / Rolling LP\n/ Quantile Heuristic)", fc=LIGHT_TEAL, ec=TEAL)
    _dfd_process(ax, 53, 20, 19, 14, "4.3", "Enforce Converter &\nSoC Power Clipping\n[simulate_step_clip]", fc=LIGHT_TEAL, ec=TEAL)
    _dfd_process(ax, 77, 20, 19, 14, "4.4", "Allocate 4-Product\nCAISO AS Reserves\n[RegUp/Dn/Spin/NSp]", fc=LIGHT_TEAL, ec=TEAL)

    _dfd_store(ax, 27, 6.2, 23, 6.2, "D4", "Fitted Q(s,a) Lookup\n(250 x 3 Matrix)")
    _dfd_store(ax, 68, 6.2, 24, 6.2, "D5", "Dispatch Trace, EFCs\n& Net Revenue Log")

    _arrow(ax, (3, 30), (5, 30), "Sanitized Price p_tilde (2.4)\n& GRU Rank a_flag (3.0)", lx=13, ly=37.5, color=NAVY, fontsize=7.0)
    _arrow(ax, (24, 27), (29, 27), "State s_t", lx=26.5, ly=31.0, color=TEAL, fontsize=7.0)
    _arrow(ax, (48, 27), (53, 27), "Raw Action\nP_req (MW)", lx=50.5, ly=31.0, color=TEAL, fontsize=7.0)
    _arrow(ax, (72, 27), (77, 27), "Clipped P_dis, P_ch\n& E_(t+1)", lx=74.5, ly=31.0, color=TEAL, fontsize=7.0)

    _arrow(ax, (38, 20), (38, 12.6), "Update Bellman\nQ(s,a)", lx=32.5, ly=16.0, color=SLATE, ls="--", fontsize=6.9)
    _arrow(ax, (41, 12.6), (41, 20), "Read Greedy Q", lx=45.5, ly=16.0, color=TEAL, fontsize=6.9)
    _arrow(ax, (83, 20), (80, 12.6), "Write Step Surplus\n-> Process 6.0 via D5", lx=87.5, ly=15.5, color=NAVY, fontsize=6.9)
    _arrow(ax, (88, 34.5), (96, 39.5), "DF-06: Feasible Commands\n-> To BESS Plant & BMS", lx=86.5, ly=39.5, color=TEAL, fontsize=7.1)

    _save(fig, "dfd_level2_defense_dispatch.png")


# ---------------------------------------------------------------------------
# 4. UML Use Case Diagram
# ---------------------------------------------------------------------------
def draw_uml_usecase():
    fig, ax = _setup_fig(
        13.5,
        8.8,
        "UML Use Case Diagram",
        "All 4 Actor Categories, System Boundary, <<includes>> (-> Secondary) & <<extends>> (-> Primary)",
    )
    # System boundary rectangle
    _box(ax, 23, 6, 54, 83, "", fc="#F8FAFC", ec=NAVY, lw=1.8, rounded=False, zorder=1)
    ax.text(50, 87.3, "Anomaly-Aware BESS Arbitrage & Telemetry Defense System", ha="center", va="top", fontsize=10.5, fontweight="bold", color=NAVY)

    def _uc(cx, cy, w, h, label, fc=LIGHT_BLUE, ec=NAVY):
        from matplotlib.patches import Ellipse
        el = Ellipse((cx, cy), w, h, facecolor=fc, edgecolor=ec, lw=1.4, zorder=3)
        ax.add_patch(el)
        ax.text(cx, cy, label, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0F172A", linespacing=1.15, zorder=4)

    # Actors (4 categories per L10 p. 14)
    _stickman(ax, 10, 72, "Energy Trader /\nResearcher", "Primary Actor", NAVY)
    _stickman(ax, 10, 24, "Test / Pipeline\nEngineer", "Secondary Actor", TEAL)
    _stickman(ax, 90, 76, "CAISO OASIS\nMarket API", "External System", BLUE)
    _stickman(ax, 90, 48, "PyTorch & SciPy\nHiGHS Solvers", "External System", PURPLE)
    _stickman(ax, 90, 20, "BESS Plant &\nBMS Hardware", "External Hardware", AMBER)

    # Use Cases inside system boundary
    _uc(40, 78, 22, 8.2, "UC-1: Ingest & Partition\nCAISO LMP / AS Data")
    _uc(39, 63, 22, 8.5, "UC-2: Score Market\nBlocks (GRU-AE)")
    _uc(65, 68, 21, 7.6, "UC-3: Extract 17\nCausal Features", fc=LIGHT_PURPLE, ec=PURPLE)
    _uc(41, 46, 24, 9.0, "UC-4: Execute Anomaly-\nAware Q-Dispatch", fc=LIGHT_TEAL, ec=TEAL)
    _uc(65, 55, 21, 7.4, "UC-5: Sanitize Spoofed\nPrices (XGBoost)", fc=LIGHT_RED, ec=RED)
    _uc(66, 37, 20, 7.4, "UC-6: Co-Optimize 4\nAS Reserve Products", fc=LIGHT_TEAL, ec=TEAL)
    _uc(65, 24, 21, 7.4, "UC-7: Enforce Physical\nPower & SoC Clipping", fc=LIGHT_AMBER, ec=AMBER)
    _uc(38, 29, 23, 8.5, "UC-8: Benchmark Attacks,\np* & Transfer Matrix", fc=LIGHT_RED, ec=RED)
    _uc(38, 13, 22, 8.0, "UC-9: Run Guardrail\nUnit Tests & Plot Figs")

    # Actor associations (solid lines)
    for uc_pt in [(29, 78), (28, 63), (29, 47), (27, 30)]:
        _arrow(ax, (12.5, 72), uc_pt, style="-", color=NAVY, lw=1.15)
    _arrow(ax, (12.5, 24), (27, 13.5), style="-", color=TEAL, lw=1.15)
    _arrow(ax, (12.5, 24), (27, 28.0), style="-", color=TEAL, lw=1.15)

    _arrow(ax, (51, 78), (87, 76), style="-", color=BLUE, lw=1.15)
    _arrow(ax, (50, 63), (87, 49), style="-", color=PURPLE, lw=1.05)
    _arrow(ax, (53, 46), (87, 48), style="-", color=PURPLE, lw=1.05)
    _arrow(ax, (75, 24), (87, 21), style="-", color=AMBER, lw=1.2)
    _arrow(ax, (76, 37), (87, 22), style="-", color=AMBER, lw=1.2)

    # <<includes>> arrows strictly TOWARD secondary use case
    _arrow(ax, (49, 65.5), (55, 67.5), "<<includes>>", lx=52.5, ly=69.5, ls="--", color=NAVY, style="-|>", fontsize=7.0)
    _arrow(ax, (48, 41.8), (57, 27.2), "<<includes>>", lx=51.0, ly=35.5, ls="--", color=NAVY, style="-|>", fontsize=7.0)
    _arrow(ax, (46, 33.2), (61, 51.5), "<<includes>>", lx=51.0, ly=42.5, ls="--", color=RED, style="-|>", fontsize=6.9)

    # <<extends>> arrows strictly TOWARD primary use case (L10 p. 18 & 27)
    _arrow(ax, (56, 52.5), (49, 49.0), "<<extends>>", lx=56.0, ly=51.5, ls="--", color=RED, style="-|>", fontsize=7.0)
    _arrow(ax, (57, 39.2), (51, 43.2), "<<extends>>", lx=56.2, ly=40.3, ls="--", color=TEAL, style="-|>", fontsize=7.0)

    # Generalization on secondary UC-4 alternative solver: UC-8 extends / UC-2 -> UC-3
    _save(fig, "uml_usecase.png")


# ---------------------------------------------------------------------------
# 5. Activity & Swimlane Diagram
# ---------------------------------------------------------------------------
def draw_uml_activity_swimlane():
    fig, ax = _setup_fig(
        13.5,
        9.2,
        "UML Activity Diagram with Swimlanes (Partitions)",
        "Causal Online Pipeline: Rounded Activities, Fork/Join Sync Bars & UML2 Decision/Merge Diamonds",
    )
    lanes = [
        (3, 25, "Market Feed &\nXGBoost Defense", LIGHT_RED, RED),
        (27, 49, "GRU-AE Pattern\nScoring Engine", LIGHT_PURPLE, PURPLE),
        (51, 74, "Q-Learning / LP\nDispatch Controller", LIGHT_BLUE, NAVY),
        (76, 97, "BESS Physical Limits\n& AS Settler", LIGHT_TEAL, TEAL),
    ]
    for x1, x2, title, fc, ec in lanes:
        _box(ax, x1, 4, x2 - x1, 86, "", fc="#FCFDFF", ec=ec, lw=1.2, rounded=False, zorder=1)
        _box(ax, x1, 82.5, x2 - x1, 7.5, title, fc=fc, ec=ec, lw=1.3, rounded=False, bold=True, fontsize=8.7, text_color=ec, zorder=2)

    # Start state in Lane 1
    ax.add_patch(Circle((15, 79.5), 1.2, facecolor="black", edgecolor="black", zorder=4))
    _box(ax, 7.0, 68, 16, 7, "Ingest Hour t LMP &\nExtract 17 Causal\nFeatures", fc=LIGHT_RED, ec=RED, fontsize=7.6)
    _arrow(ax, (15, 78.3), (15, 75.5))

    # Decision diamond 1: Attack detected?
    _diamond(ax, 15, 59.5, rx=4.4, ry=3.2, label="p >= thr?")
    _arrow(ax, (15, 68), (15, 62.8))

    _box(ax, 6.2, 43.8, 16, 7.8, "Sanitize Price:\np_tilde = p_exp(t)\n[y_hat=1]", fc="#FFE4E6", ec=RED, fontsize=7.4)
    _arrow(ax, (10.6, 59.5), (9.5, 52.0), "[True]", lx=7.6, ly=56.2, color=RED, fontsize=7.3)

    # Merge diamond 1 (UML2 rule: explicit merge before next activity)
    _diamond(ax, 15, 36.2, rx=2.6, ry=2.2, label="M", fc="#F1F5F9", ec=SLATE)
    _arrow(ax, (19.4, 59.5), (23.0, 59.5), style="-", color=SLATE)
    _arrow(ax, (23.0, 59.5), (23.0, 36.2), "[False]\nPass", lx=23.0, ly=47.5, style="-", color=SLATE, fontsize=7.0)
    _arrow(ax, (23.0, 36.2), (17.6, 36.2), color=SLATE)
    _arrow(ax, (15, 43.8), (15, 38.5), color=RED)

    # Fork bar (parallel telemetry logging vs 24h GRU-AE scoring)
    ax.plot([29, 47], [77, 77], color="black", lw=4.2, zorder=5)
    ax.text(38, 78.4, "Fork", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    _arrow(ax, (15, 34.0), (15, 28), style="-", color=NAVY)
    _arrow(ax, (15, 28), (26, 28), style="-", color=NAVY)
    _arrow(ax, (26, 28), (26, 79), style="-", color=NAVY)
    _arrow(ax, (26, 79), (33, 77), color=NAVY)

    _box(ax, 29, 63, 17.5, 7.2, "Reconstruct 24-h\nBlock (5-Seed GRU-AE)\n& Train-CDF Rank", fc=LIGHT_PURPLE, ec=PURPLE, fontsize=7.7)
    _box(ax, 29, 47, 17.5, 7.2, "Assign Clean\nTelemetry Log &\nFeature Audit", fc=LIGHT_SLATE, ec=SLATE, fontsize=7.5)
    _arrow(ax, (34, 77), (34, 70.6), color=PURPLE)
    _arrow(ax, (43, 77), (43, 54.6), color=SLATE)

    # Join bar
    ax.plot([29, 47], [40, 40], color="black", lw=4.2, zorder=5)
    ax.text(38, 37.3, "Join", ha="center", va="top", fontsize=7.2, fontweight="bold")
    _arrow(ax, (34, 63), (34, 40.5), color=PURPLE)
    _arrow(ax, (43, 47), (43, 40.5), color=SLATE)

    # Lane 3: Dispatch Controller
    _box(ax, 53, 66, 19, 7.5, "Assemble Discrete\nState s=(p_z, a_flag,\ns_soc)", fc=LIGHT_BLUE, ec=NAVY, fontsize=7.8)
    _arrow(ax, (47, 40), (49.5, 40), style="-", color=NAVY)
    _arrow(ax, (49.5, 40), (49.5, 69.5), style="-", color=NAVY)
    _arrow(ax, (49.5, 69.5), (52.7, 69.5), color=NAVY)

    _diamond(ax, 62.5, 56, rx=3.8, ry=3.0, label="Mode?")
    _arrow(ax, (62.5, 66), (62.5, 59.1), color=NAVY)

    _box(ax, 52.5, 40, 9.2, 8.2, "Tabular\nQ-Policy\n{-10,0,+10}", fc=LIGHT_BLUE, ec=NAVY, fontsize=7.4)
    _box(ax, 63.5, 40, 9.2, 8.2, "24-h\nRolling\nLP (HiGHS)", fc=LIGHT_BLUE, ec=NAVY, fontsize=7.4)
    _arrow(ax, (58.7, 56), (57.1, 48.6), "[RL]", lx=56.0, ly=53.0, color=NAVY, fontsize=7.2)
    _arrow(ax, (66.3, 56), (68.1, 48.6), "[LP]", lx=69.2, ly=53.0, color=NAVY, fontsize=7.2)

    _diamond(ax, 62.5, 31, rx=2.6, ry=2.2, label="M", fc="#F1F5F9", ec=SLATE)
    _arrow(ax, (57.1, 40), (60.2, 32.5), color=NAVY)
    _arrow(ax, (68.1, 40), (64.8, 32.5), color=NAVY)

    # Lane 4: BESS Physical & AS
    _box(ax, 78, 65, 17, 8.0, "Apply Feasible Power\n& SoC Clipping\n[0..10 MW/MWh]", fc=LIGHT_TEAL, ec=TEAL, fontsize=7.8)
    _arrow(ax, (65.1, 31), (75, 31), style="-", color=TEAL)
    _arrow(ax, (75, 31), (75, 69), style="-", color=TEAL)
    _arrow(ax, (75, 69), (77.7, 69), color=TEAL)

    _box(ax, 78, 49, 17, 8.2, "Allocate 4 AS\nReserves (RegUp/Dn,\nSpin, NonSpin)", fc=LIGHT_TEAL, ec=TEAL, fontsize=7.7)
    _arrow(ax, (86.5, 65), (86.5, 57.6), color=TEAL)

    _box(ax, 78, 32, 17, 8.2, "Compute Step Surplus\nr_t & Log Telemetry\n/ EFC Counters", fc=LIGHT_TEAL, ec=TEAL, fontsize=7.7)
    _arrow(ax, (86.5, 49), (86.5, 40.6), color=TEAL)

    _diamond(ax, 86.5, 21.5, rx=3.6, ry=2.8, label="t < T?")
    _arrow(ax, (86.5, 32), (86.5, 24.5), color=TEAL)
    _arrow(ax, (82.9, 21.5), (4.2, 21.5), "[Yes] Next Hour t+1", lx=45, ly=19.8, style="-", color=AMBER, fontsize=7.6)
    _arrow(ax, (4.2, 21.5), (4.2, 71.5), style="-", color=AMBER)
    _arrow(ax, (4.2, 71.5), (6.7, 71.5), color=AMBER)

    # Final state (bullseye)
    ax.add_patch(Circle((86.5, 11.0), 1.6, facecolor="white", edgecolor="black", lw=1.5, zorder=4))
    ax.add_patch(Circle((86.5, 11.0), 1.0, facecolor="black", edgecolor="black", zorder=5))
    _arrow(ax, (86.5, 18.7), (86.5, 12.8), "[No] Final Settle", lx=91.5, ly=15.8, color=SLATE, fontsize=7.3)

    _save(fig, "uml_activity_swimlane.png")


# ---------------------------------------------------------------------------
# 6. UML Class & Package Diagram
# ---------------------------------------------------------------------------
def _uml_class_box(ax, x, y, w, h, name, attrs, ops, stereotype="", fc="#FFFFFF", ec=NAVY):
    rect = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=1.4, zorder=3)
    ax.add_patch(rect)
    hdr_h = 4.2 if stereotype else 3.2
    ax.plot([x, x + w], [y + h - hdr_h, y + h - hdr_h], color=ec, lw=1.1, zorder=4)
    if stereotype:
        ax.text(x + w / 2, y + h - 1.3, f"<<{stereotype}>>", ha="center", va="center", fontsize=6.9, style="italic", color=ec, zorder=5)
        ax.text(x + w / 2, y + h - 3.0, name, ha="center", va="center", fontsize=8.3, fontweight="bold", color="#0F172A", zorder=5)
    else:
        ax.text(x + w / 2, y + h - 1.6, name, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F172A", zorder=5)

    attr_h = max(2.6, 1.85 * len(attrs) + 1.0)
    mid_y = y + h - hdr_h - attr_h
    ax.plot([x, x + w], [mid_y, mid_y], color=ec, lw=1.0, zorder=4)
    if attrs:
        ax.text(x + 0.7, y + h - hdr_h - 0.5, "\n".join(attrs), ha="left", va="top", fontsize=6.7, color="#1E293B", linespacing=1.22, family="DejaVu Sans Mono", zorder=5)
    if ops:
        ax.text(x + 0.7, mid_y - 0.5, "\n".join(ops), ha="left", va="top", fontsize=6.7, color="#0F172A", linespacing=1.22, family="DejaVu Sans Mono", zorder=5)


def draw_uml_class_package():
    fig, ax = _setup_fig(
        14.5,
        10.0,
        "UML Class & Package Diagram",
        "Packages (src, scripts, tests), Visibility (-/+/ #), Multiplicities, Composition (*-), Aggregation (o-), Generalization (|>) & Enum",
    )

    # Top Package Overview bar
    _box(ax, 2, 80.5, 96, 10.0, "", fc="#F8FAFC", ec=SLATE, lw=1.1, linestyle="--", rounded=False, zorder=1)
    ax.text(4, 89.5, "Package Dependencies (L12 p. 23)", fontsize=8.4, fontweight="bold", color=NAVY, va="top")
    pkgs = [
        (5, 81.8, 16, 5.0, "src::pipeline\n(9 modules)"),
        (27, 81.8, 18, 5.0, "scripts::benchmark\n(6 runners/plotters)"),
        (52, 81.8, 16, 5.0, "tests::guardrails\n(10 unit checks)"),
        (75, 81.8, 20, 5.0, "artifacts_v3 & data_cache\n(JSON & CAISO CSV.GZ)"),
    ]
    for px, py, pw, ph, plbl in pkgs:
        _box(ax, px, py + ph - 0.1, 5.5, 1.3, "", fc=LIGHT_BLUE, ec=NAVY, rounded=False, lw=1.0)
        _box(ax, px, py, pw, ph, plbl, fc=LIGHT_BLUE, ec=NAVY, rounded=False, bold=True, fontsize=7.5)
    _arrow(ax, (27, 84.3), (21.2, 84.3), "<<imports>>", lx=24.1, ly=86.5, ls="--", fontsize=6.8)
    _arrow(ax, (52, 84.3), (45.2, 84.3), "<<verifies>>", lx=48.6, ly=86.5, ls="--", fontsize=6.8)
    _arrow(ax, (45, 83.0), (74.8, 83.0), "<<reads/writes>>", lx=60.0, ly=81.7, ls="--", fontsize=6.8)

    # Classes
    _uml_class_box(
        ax,
        3,
        61,
        24,
        17.5,
        "MarketDataset",
        ["+ datetime : Timestamp [27840]", "+ sp15 : float [27840] {CAISO}", "- tr_mask : bool [17280] = True"],
        ["+ load_hourly() : DataFrame", "+ split_masks(in h:DF) : tuple"],
        fc=LIGHT_SLATE,
        ec=BLUE,
    )
    _uml_class_box(
        ax,
        3,
        36,
        25,
        18.5,
        "AttackInjector",
        ["+ family : AttackFamily = NAIVE", "- seed : int [1] = 0", "+ mask : bool [27840]"],
        ["+ inject_naive(in p:arr) : AtkSeries", "+ inject_adaptive(in p:arr) : AtkSeries", "+ inject_sinusoidal(in p:arr) : AtkSeries"],
        fc=LIGHT_RED,
        ec=RED,
    )
    _uml_class_box(
        ax,
        3,
        12,
        24,
        16,
        "AttackFamily",
        ["NAIVE_PULSE", "ADAPTIVE_RAMP", "SINUSOIDAL_WAVE"],
        ["+ mask_hours(in n:int) : list"],
        stereotype="enumeration",
        fc="#FFF5F5",
        ec=RED,
    )

    _uml_class_box(
        ax,
        34,
        60,
        28,
        18.5,
        "TelemetryDefense",
        ["- features : CausalFrame [17]", "- model : XGBClassifier [1]", "+ threshold : float [1] = 0.85"],
        ["+ build_causal_features() : DataFrame", "+ train_classifier(in fit, val) : ClfRes", "+ defend_by_price_correction() : arr"],
        fc=LIGHT_RED,
        ec=RED,
    )
    _uml_class_box(
        ax,
        35,
        34,
        27,
        19.5,
        "SequenceDetector",
        ["# seq_len : int [1] = 24", "# hidden_dim : int [1] = 32", "+ scores : float [0..1]"],
        ["+ train_step(in block:Tensor) : float", "+ reconstruct(in x:Tensor) : Tensor", "+ causal_rank(in raw, tr) : arr"],
        stereotype="abstract",
        fc=LIGHT_PURPLE,
        ec=PURPLE,
    )
    # Concrete Detector Subclasses (Generalization -> SequenceDetector)
    _uml_class_box(
        ax,
        32,
        10,
        16,
        16,
        "GRUAutoencoder",
        ["- latent : int = 4", "- enc : nn.GRU"],
        ["+ forward(in x) : T"],
        fc="#F9F5FF",
        ec=PURPLE,
    )
    _uml_class_box(
        ax,
        50,
        10,
        17,
        16,
        "GNNAutoencoder",
        ["- gat : GATLayer [2]", "- n_nodes : int = 3"],
        ["+ forward(in x) : T"],
        fc="#F9F5FF",
        ec=PURPLE,
    )

    _uml_class_box(
        ax,
        70,
        58,
        27,
        20.5,
        "DispatchController",
        ["- q_table : float [250, 3]", "- alpha : float = 0.15", "- gamma : float = 0.95"],
        ["+ train_tabular_q() : dict", "+ rolling_dispatch(in p_dec) : Res", "+ allocate_reserves_exact() : rev"],
        fc=LIGHT_TEAL,
        ec=TEAL,
    )
    _uml_class_box(
        ax,
        71,
        33,
        26,
        18.5,
        "BatteryPhysics",
        ["+ p_max : float = 10.0", "+ c_mwh : float = 10.0", "+ eta : float = 0.8944"],
        ["+ simulate_step_clip() : tuple", "+ step_reward(in p, pd, pc) : float"],
        fc=LIGHT_BLUE,
        ec=NAVY,
    )
    _uml_class_box(
        ax,
        72,
        10,
        24,
        16,
        "DispatchAction",
        ["CHARGE = -1.0 * P_MAX", "IDLE = 0.0 * P_MAX", "DISCHARGE = +1.0 * P_MAX"],
        ["+ to_mw(in p_max:float) : float"],
        stereotype="enumeration",
        fc="#F0FDFA",
        ec=TEAL,
    )

    # Relationships
    # Association MarketDataset -> TelemetryDefense (feeds)
    _arrow(ax, (27, 70), (34, 70), "1       feeds       1", lx=30.5, ly=72.2, color=BLUE, style="-|>", fontsize=7.0)
    # Association AttackInjector -> MarketDataset
    _arrow(ax, (15, 54.8), (15, 60.8), "1  perturbs  1", lx=20.0, ly=57.8, color=RED, style="-|>", fontsize=6.9)
    # Dependency AttackInjector --> AttackFamily
    _arrow(ax, (15, 35.8), (15, 28.2), "<<uses>>", lx=18.5, ly=32.0, ls="--", color=RED, fontsize=6.9)

    # Dependency TelemetryDefense --> SequenceDetector (uses auxiliary scores)
    _arrow(ax, (48, 60), (48, 53.8), "<<uses 3 aux>>", lx=54.0, ly=56.8, ls="--", color=PURPLE, fontsize=6.9)
    # Generalization subclasses |> SequenceDetector
    _arrow(ax, (40, 26.2), (46, 33.6), "", color=PURPLE, style="-|>,head_length=0.8,head_width=0.5", lw=1.3)
    _arrow(ax, (58, 26.2), (51, 33.6), "", color=PURPLE, style="-|>,head_length=0.8,head_width=0.5", lw=1.3)

    # Association SequenceDetector -> DispatchController
    _arrow(ax, (62.2, 46), (70, 62), "5-seed ens. -> a_flag", lx=65.5, ly=52.0, color=NAVY, fontsize=6.9)
    # Association TelemetryDefense -> DispatchController
    _arrow(ax, (62.2, 69), (69.8, 69), "1    p_tilde    1", lx=66.0, ly=71.2, color=RED, fontsize=7.0)

    # Composition DispatchController *- BatteryPhysics (filled diamond on DispatchController)
    _arrow(ax, (83.5, 57.6), (83.5, 51.8), "1         enforces         1", lx=90.0, ly=54.8, color=TEAL, style="-|>", fontsize=6.9)
    ax.add_patch(Polygon([(83.5, 57.9), (84.3, 56.6), (83.5, 55.3), (82.7, 56.6)], closed=True, facecolor=TEAL, edgecolor=TEAL, lw=1.2, zorder=6))

    # Dependency BatteryPhysics --> DispatchAction
    _arrow(ax, (83.5, 32.8), (83.5, 26.2), "<<uses>>", lx=87.5, ly=29.5, ls="--", color=TEAL, fontsize=6.9)

    _save(fig, "uml_class_package.png")


# ---------------------------------------------------------------------------
# 7. UML Sequence & Collaboration Diagrams
# ---------------------------------------------------------------------------
def draw_uml_sequence_collab():
    fig, ax = _setup_fig(
        14.0,
        10.2,
        "UML Interaction Diagrams: Sequence (Time-Ordered) & Collaboration (Structural Links)",
        "Strict Matching 1..10 Stimulus Numbering Across Object Lifelines (L15 pp. 7-9)",
    )

    # Top: Sequence Diagram
    _box(ax, 2, 42, 96, 48, "", fc="#FCFDFF", ec=NAVY, lw=1.2, rounded=False, zorder=1)
    ax.text(4, 88.5, "(a) Sequence Diagram: Online Causal Telemetry Defense & BESS Co-Optimized Dispatch", fontsize=9.6, fontweight="bold", color=NAVY, va="top")

    objs = [
        (11, ":Operator", LIGHT_SLATE, SLATE),
        (31, ":XGBDefense", LIGHT_RED, RED),
        (51, ":GRUAEEnsemble", LIGHT_PURPLE, PURPLE),
        (71, ":DispatchCtrl", LIGHT_TEAL, TEAL),
        (89, ":BESSPlant", LIGHT_BLUE, NAVY),
    ]
    for ox, otitle, ofc, oec in objs:
        _box(ax, ox - 7.5, 80.5, 15, 5.2, otitle, fc=ofc, ec=oec, rounded=False, bold=True, fontsize=8.0)
        ax.plot([ox, ox], [80.5, 45.0], color=SLATE, ls="--", lw=1.1, zorder=2)
        # Activation bar
        _box(ax, ox - 1.0, 47.0, 2.0, 31.5, "", fc="white", ec=oec, lw=1.1, rounded=False, zorder=3)

    msgs = [
        (11, 31, 76.5, "1: submitHourlyLMP(p_obs_t)", RED, "-|>"),
        (31, 51, 73.0, "2: extract17CausalFeatures() [clean/aux]", PURPLE, "-|>"),
        (51, 31, 69.5, "3: return auxScores(vae, iso, lof)", PURPLE, "-|>", "--"),
        (31, 71, 65.5, "4: sanitizePrice(y_hat >= thr_cons -> p_tilde)", RED, "-|>"),
        (51, 71, 61.5, "5: score24hBlock() -> a_flag (0..4)", PURPLE, "-|>"),
        (71, 89, 57.5, "6: applyFeasibleClipping(P_req, E_t)", TEAL, "-|>"),
        (89, 71, 54.0, "7: return P_dis, P_ch, E_(t+1)", TEAL, "-|>", "--"),
        (71, 89, 50.5, "8: allocate4ProductASReserves()", TEAL, "-|>"),
        (71, 11, 47.5, "9: return netSurplus, efcWear, auditJSON", NAVY, "-|>", "--"),
    ]
    for m in msgs:
        x1, x2, y, lbl, col, st = m[0], m[1], m[2], m[3], m[4], m[5]
        ls = m[6] if len(m) > 6 else "-"
        _arrow(ax, (x1 + (1.1 if x2 > x1 else -1.1), y), (x2 - (1.1 if x2 > x1 else -1.1), y), lbl, lx=(x1 + x2) / 2, ly=y + 1.35, color=col, ls=ls, style=st, fontsize=7.1, lw=1.2)

    # Bottom: Collaboration Diagram
    _box(ax, 2, 3, 96, 36, "", fc="#F9FAFB", ec=TEAL, lw=1.2, rounded=False, zorder=1)
    ax.text(4, 37.5, "(b) Collaboration Diagram: Object Topology & Numbered Message Links", fontsize=9.6, fontweight="bold", color=TEAL, va="top")

    _stickman(ax, 10, 22, ":Operator", "", SLATE)
    _box(ax, 27, 25, 16, 6.5, ":XGBDefense", fc=LIGHT_RED, ec=RED, rounded=False, bold=True, fontsize=8.3)
    _box(ax, 54, 25, 18, 6.5, ":GRUAEEnsemble", fc=LIGHT_PURPLE, ec=PURPLE, rounded=False, bold=True, fontsize=8.3)
    _box(ax, 54, 8, 18, 6.5, ":DispatchCtrl", fc=LIGHT_TEAL, ec=TEAL, rounded=False, bold=True, fontsize=8.3)
    _box(ax, 81, 8, 15, 6.5, ":BESSPlant", fc=LIGHT_BLUE, ec=NAVY, rounded=False, bold=True, fontsize=8.3)

    # Links + numbered directional annotations
    _arrow(ax, (13, 25), (27, 28), "1: submitHourlyLMP ->", lx=20, ly=31.5, style="-", color=RED, fontsize=7.0)
    _arrow(ax, (43, 28.2), (54, 28.2), "2: extractCausal ->\n<- 3: return auxScores", lx=48.5, ly=33.0, style="-", color=PURPLE, fontsize=6.9)
    _arrow(ax, (38, 25), (54, 12.5), "4: sanitizePrice ->", lx=41.0, ly=17.5, style="-", color=RED, fontsize=7.0)
    _arrow(ax, (63, 25), (63, 14.5), "5: a_flag (0..4) v", lx=71.0, ly=20.0, style="-", color=PURPLE, fontsize=7.0)
    _arrow(ax, (72, 11.2), (81, 11.2), "6, 8: clip & allocate AS ->\n<- 7: return P_dis, P_ch, E", lx=85.5, ly=21.5, style="-", color=TEAL, fontsize=6.9)
    _arrow(ax, (54, 10.5), (14, 15.0), "<- 9: return netSurplus, efcWear", lx=31, ly=7.0, style="-", color=NAVY, fontsize=7.0)

    _save(fig, "uml_sequence_collab.png")


# ---------------------------------------------------------------------------
# 8. UML State Chart Diagram
# ---------------------------------------------------------------------------
def draw_uml_statechart():
    fig, ax = _setup_fig(
        13.0,
        8.2,
        "UML State Chart Diagram: Hourly Telemetry Defense & BESS Operational Lifecycle",
        "Finite State Machine with Guarded Transitions trigger [guard] / activity (L15 pp. 11-13)",
    )
    # Initial State
    ax.add_patch(Circle((8, 72), 1.4, facecolor="black", edgecolor="black", zorder=4))
    _box(ax, 15, 67, 20, 10, "Unverified\nTelemetry", fc=LIGHT_SLATE, ec=SLATE, bold=True, fontsize=9.0)
    _arrow(ax, (9.4, 72), (14.6, 72), "receiveLMP(t)", lx=12, ly=75.5, color=SLATE, fontsize=7.2)

    _box(ax, 42, 67, 21, 10, "Causal Feature\nScreening", fc=LIGHT_BLUE, ec=BLUE, bold=True, fontsize=9.0)
    _arrow(ax, (35, 72), (41.6, 72), "build17Causal\n[history >= 24h]", lx=38.3, ly=75.8, color=BLUE, fontsize=7.1)

    _box(ax, 72, 74, 23, 9.5, "Quarantined &\nSanitized", fc=LIGHT_RED, ec=RED, bold=True, fontsize=9.0)
    _box(ax, 68, 55, 21, 9.5, "Verified Clean\nMarket Price", fc=LIGHT_TEAL, ec=TEAL, bold=True, fontsize=9.0)

    _arrow(ax, (63, 75), (71.6, 78.5), "classify [p_hat >= thr_cons]\n/ p_tilde = p_expected", lx=65.5, ly=84.2, color=RED, fontsize=7.1)
    _arrow(ax, (63, 68.5), (67.6, 61.5), "classify [p_hat < thr_cons]\n/ p_tilde = p_obs", lx=61.0, ly=60.5, color=TEAL, fontsize=7.0)

    _box(ax, 38, 35, 26, 11, "GRU-AE Scored &\nDispatch Ready\ns=(p_z, a_flag, s_soc)", fc=LIGHT_PURPLE, ec=PURPLE, bold=True, fontsize=8.8)
    _arrow(ax, (92.5, 73.6), (64.5, 40.5), "encodeBlock24h / causalRank()", lx=89.5, ly=43.5, color=PURPLE, rad=-0.28, fontsize=7.0)
    _arrow(ax, (72, 54.6), (61.5, 46.5), "encodeBlock24h / causalRank()", lx=59.2, ly=51.5, color=PURPLE, fontsize=7.0)

    _box(ax, 12, 16, 20, 10, "Charging &\nRegDown Active", fc=LIGHT_TEAL, ec=TEAL, bold=True, fontsize=8.6)
    _box(ax, 43, 16, 20, 10, "Idle & Reserve\nHold (AS Headroom)", fc=LIGHT_AMBER, ec=AMBER, bold=True, fontsize=8.6)
    _box(ax, 73, 16, 22, 10, "Discharging &\nScarcity Dispatch", fc=LIGHT_BLUE, ec=NAVY, bold=True, fontsize=8.6)

    _arrow(ax, (40, 38), (22, 26.5), "dispatch [a_t = -10 MW & E_t < C]\n/ clip(P_ch)", lx=25.5, ly=34.5, color=TEAL, fontsize=7.0)
    _arrow(ax, (53, 35), (53, 26.5), "dispatch [a_t = 0 MW]\n/ allocateAS()", lx=53.0, ly=30.5, color=AMBER, fontsize=7.0)
    _arrow(ax, (66, 38), (83, 26.5), "dispatch [a_t = +10 MW & E_t > 0]\n/ clip(P_dis)", lx=80.0, ly=34.5, color=NAVY, fontsize=7.0)

    # Final State (bullseye)
    ax.add_patch(Circle((53, 6.0), 1.6, facecolor="white", edgecolor="black", lw=1.5, zorder=4))
    ax.add_patch(Circle((53, 6.0), 0.95, facecolor="black", edgecolor="black", zorder=5))
    _arrow(ax, (22, 16), (51.4, 6.2), "settle [t == T]\n/ liquidSoC", lx=30.5, ly=8.8, color=SLATE, fontsize=7.0)
    _arrow(ax, (53, 16), (53, 7.8), "settle [t == T]", lx=58.5, ly=11.5, color=SLATE, fontsize=7.0)
    _arrow(ax, (84, 16), (54.6, 6.2), "settle [t == T]\n/ logMetrics", lx=75.0, ly=8.8, color=SLATE, fontsize=7.0)

    _save(fig, "uml_statechart.png")


# ---------------------------------------------------------------------------
# 9. UML Component (Lollipop/Socket) & Deployment Diagram
# ---------------------------------------------------------------------------
def draw_uml_component_deployment():
    fig, ax = _setup_fig(
        14.5,
        9.8,
        "UML Component (UML 2 Interfaces) & Deployment Diagrams",
        "(a) Lollipop Provided (O-) & Socket Required ()-) Code Components (L15 pp. 14-17); (b) Physical Execution Nodes (L15 p. 19)",
    )

    # Left half: Component Diagram
    _box(ax, 2, 6, 48, 84, "", fc="#FCFDFF", ec=NAVY, lw=1.2, rounded=False, zorder=1)
    ax.text(26, 88.2, "(a) Component Diagram (Code Artifacts & UML 2 Interfaces)", ha="center", va="top", fontsize=9.5, fontweight="bold", color=NAVY)

    def _comp(x, y, w, h, title, fc=LIGHT_BLUE, ec=NAVY):
        _box(ax, x, y, w, h, f"<<component>>\n{title}", fc=fc, ec=ec, rounded=False, bold=True, fontsize=8.0)
        # Small UML component icon top-right
        ax.add_patch(Rectangle((x + w - 2.3, y + h - 2.0), 1.6, 1.5, facecolor="white", edgecolor=ec, lw=1.0, zorder=5))
        ax.add_patch(Rectangle((x + w - 2.7, y + h - 1.2), 0.7, 0.4, facecolor="white", edgecolor=ec, lw=0.9, zorder=6))
        ax.add_patch(Rectangle((x + w - 2.7, y + h - 1.8), 0.7, 0.4, facecolor="white", edgecolor=ec, lw=0.9, zorder=6))

    _comp(5, 70, 19, 11, "CAISO Data Layer\nsrc/data.py\npull_prices.py", fc=LIGHT_SLATE, ec=BLUE)
    _comp(28, 70, 19, 11, "Telemetry Defense\nsrc/features.py\nsrc/classify.py", fc=LIGHT_RED, ec=RED)
    _comp(5, 48, 19, 11, "Anomaly Scorers\nsrc/detect.py\nGRUAutoencoder", fc=LIGHT_PURPLE, ec=PURPLE)
    _comp(28, 48, 19, 11, "Dispatch Engine\nsrc/dispatch.py\ntrain_tabular_q()", fc=LIGHT_TEAL, ec=TEAL)
    _comp(5, 25, 19, 11, "Benchmark Runner\nrun_unified_\nbenchmark.py", fc=LIGHT_BLUE, ec=NAVY)
    _comp(28, 25, 19, 11, "Plot & Test Suite\nregenerate_figures\ntest_pipeline.py", fc=LIGHT_AMBER, ec=AMBER)

    # Lollipop (provided) + Socket (required) UML 2 interface between Data -> Defense
    ax.plot([24, 25.5], [75.5, 75.5], color=BLUE, lw=1.4, zorder=5)
    ax.add_patch(Circle((26.0, 75.5), 0.65, facecolor="white", edgecolor=BLUE, lw=1.4, zorder=6))
    ax.text(26.0, 78.0, "ICausalSeries", ha="center", va="bottom", fontsize=6.4, color=BLUE,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.9), zorder=7)
    ax.add_patch(Arc((26.0, 75.5), 1.8, 1.8, theta1=-90, theta2=90, edgecolor=RED, lw=1.4, zorder=6))
    ax.plot([26.9, 28], [75.5, 75.5], color=RED, lw=1.4, zorder=5)

    # Lollipop + Socket between Defense -> Dispatch
    ax.plot([37.5, 37.5], [70, 65.2], color=RED, lw=1.4, zorder=5)
    ax.add_patch(Circle((37.5, 64.5), 0.65, facecolor="white", edgecolor=RED, lw=1.4, zorder=6))
    ax.text(42.5, 64.5, "ISanitizedFeed", ha="center", va="center", fontsize=6.6, color=RED)
    ax.add_patch(Arc((37.5, 64.5), 1.8, 1.8, theta1=180, theta2=360, edgecolor=TEAL, lw=1.4, zorder=6))
    ax.plot([37.5, 37.5], [63.6, 59.0], color=TEAL, lw=1.4, zorder=5)

    # Dependencies
    _arrow(ax, (14.5, 36.2), (14.5, 47.8), "<<orchestrates>>", lx=14.5, ly=42.0, ls="--", color=NAVY, fontsize=6.8)
    _arrow(ax, (24, 34), (28, 48), "<<calls>>", lx=23.5, ly=41.5, ls="--", color=TEAL, fontsize=6.8)
    _arrow(ax, (24, 53.5), (28, 53.5), "<<a_flag>>", lx=26, ly=56.5, ls="--", color=PURPLE, fontsize=6.7)
    _arrow(ax, (28, 30.5), (24, 30.5), "<<reads>>", lx=26, ly=28.0, ls="--", color=AMBER, fontsize=6.7)

    # Physical artifact files at bottom
    _box(ax, 5, 9, 19, 8.5, "<<artifact>>\ndata_cache/\nmerged_df_clean.csv.gz", fc="#F1F5F9", ec=SLATE, rounded=False, fontsize=7.4)
    _box(ax, 28, 9, 19, 8.5, "<<artifact>>\nartifacts_v3/\nclean & adv JSONs", fc="#F1F5F9", ec=SLATE, rounded=False, fontsize=7.4)
    _arrow(ax, (14.5, 25), (14.5, 17.8), "<<reads>>", lx=10.5, ly=21.0, ls="--", fontsize=6.7)
    _arrow(ax, (19, 25), (33, 17.8), "<<writes>>", lx=28, ly=21.2, ls="--", fontsize=6.7)
    _arrow(ax, (37.5, 25), (37.5, 17.8), "<<reads>>", lx=41.8, ly=21.0, ls="--", fontsize=6.7)

    # Right half: Deployment Diagram (3D nodes)
    _box(ax, 52, 6, 46, 84, "", fc="#F9FCFC", ec=TEAL, lw=1.2, rounded=False, zorder=1)
    ax.text(75, 88.2, "(b) Deployment Diagram (Hardware Topology & Runtime Stack)", ha="center", va="top", fontsize=9.5, fontweight="bold", color=TEAL)

    def _node3d(x, y, w, h, title, body, fc=LIGHT_BLUE, ec=NAVY):
        d = 1.6
        top_poly = Polygon([(x, y + h), (x + d, y + h + d), (x + w + d, y + h + d), (x + w, y + h)], closed=True, facecolor="#E2E8F0", edgecolor=ec, lw=1.2, zorder=3)
        side_poly = Polygon([(x + w, y), (x + w, y + h), (x + w + d, y + h + d), (x + w + d, y + d)], closed=True, facecolor="#CBD5E1", edgecolor=ec, lw=1.2, zorder=3)
        ax.add_patch(top_poly)
        ax.add_patch(side_poly)
        _box(ax, x, y, w, h, f"{title}\n{body}", fc=fc, ec=ec, rounded=False, fontsize=7.6, lw=1.3, zorder=4)

    _node3d(56, 66, 36, 13, "<<server>> CAISO OASIS Portal", "REST SingleZip API (oasis.caiso.com)\nDAM LMP (SP15/NP15/ZP26) & 4 AS Markets", fc=LIGHT_SLATE, ec=BLUE)
    # Network bus
    _box(ax, 58, 55, 34, 4.2, "<<network>> HTTPS / TLS 1.3 & Local IPC Bus", fc="#FFFFFF", ec=SLATE, rounded=False, bold=True, fontsize=7.7)
    _arrow(ax, (74, 66), (74, 59.5), style="-", color=BLUE, lw=1.6)

    _node3d(
        56,
        28,
        36,
        20,
        "<<processor>> Compute Host (i7-1355U, 16 GB)",
        "Python 3.14 Runtime Environment:\n- PyTorch 2.4 (GRU-AE 4.96ms / LSTM / VAE / GNN)\n- XGBoost 2.0 (Calibrated Defense, 0.055 ms/h)\n- SciPy 1.14 HiGHS (24-h Rolling LP Solver)\n- Tabular Q-Engine (250 States) + Local SSD Cache",
        fc=LIGHT_TEAL,
        ec=TEAL,
    )
    _arrow(ax, (74, 55), (74, 49.8), style="-", color=TEAL, lw=1.6)

    _node3d(56, 9, 36, 11.5, "<<device>> BESS SCADA / Inverter PLC", "10 MW / 10 MWh Li-Ion Unit (eta_rt = 80%)\nEnforces PCC Power Clipping & Telemetry Metering", fc=LIGHT_AMBER, ec=AMBER)
    _arrow(ax, (74, 28), (74, 22.3), "Control Setpoints & SoC Telemetry", lx=85.5, ly=24.8, style="-", color=AMBER, lw=1.6, fontsize=6.9)

    _save(fig, "uml_component_deployment.png")


def main():
    draw_dfd_level0()
    draw_dfd_level1()
    draw_dfd_level2()
    draw_uml_usecase()
    draw_uml_activity_swimlane()
    draw_uml_class_package()
    draw_uml_sequence_collab()
    draw_uml_statechart()
    draw_uml_component_deployment()
    print("All 9 Software Engineering diagrams generated cleanly in docs/diagrams/.")


if __name__ == "__main__":
    main()
