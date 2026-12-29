import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os

# Set matplotlib parameters
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 8.0,
    "mathtext.fontset": "stix",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

def generate_test_arch():
    # Canvas size: 7.16 inches wide (full IEEE \textwidth) x 2.92 inches high
    fig, ax = plt.subplots(figsize=(7.16, 2.92), dpi=300)
    ax.set_xlim(0, 36.0)
    ax.set_ylim(0, 14.8)
    ax.axis("off")

    def draw_card(cx, cy, w, h, header_text, bg_color="#f8fafc", edge_color="#cbd5e1"):
        x, y = cx - w/2, cy - h/2
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.35",
                           linewidth=0.8, edgecolor=edge_color, facecolor=bg_color, zorder=1)
        ax.add_patch(p)
        ax.text(cx, cy + h/2 - 0.46, header_text, ha="center", va="center",
                fontsize=6.4, weight="bold", color="#1e293b", zorder=2)

    def draw_box(cx, cy, w, h, title, subtitle="", bg_color="white", edge_color="#64748b",
                 t_size=5.7, s_size=5.0, t_weight="bold", s_weight="normal", lw=0.7):
        x, y = cx - w/2, cy - h/2
        b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.20",
                            linewidth=lw, edgecolor=edge_color, facecolor=bg_color, zorder=3)
        ax.add_patch(b)
        if subtitle:
            ax.text(cx, cy + 0.28*h/2, title, ha="center", va="center", fontsize=t_size,
                    weight=t_weight, color="#0f172a", zorder=4)
            ax.text(cx, cy - 0.38*h/2, subtitle, ha="center", va="center", fontsize=s_size,
                    weight=s_weight, color="#334155", zorder=4)
        else:
            ax.text(cx, cy, title, ha="center", va="center", fontsize=t_size,
                    weight=t_weight, color="#0f172a", zorder=4)

    def draw_arrow(x1, y1, x2, y2, color="#334155", lw=0.8, style="-|>"):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=6,
                            linewidth=lw, color=color, zorder=5, shrinkA=0, shrinkB=0)
        ax.add_patch(a)

    def draw_line(x1, y1, x2, y2, color="#334155", lw=0.8):
        ax.plot([x1, x2], [y1, y2], color=color, linewidth=lw, zorder=5)

    # =========================================================================
    # 1. Background Cards for Major Pipeline Modules
    # =========================================================================
    # Card 1: Data & Preprocessing (x in [0.5, 8.3], width=7.8)
    draw_card(4.4, 7.3, 7.8, 14.0, "DATA & PREPROCESSING", "#f1f5f9", "#cbd5e1")

    # Card 2: Cascade Detection (x in [9.0, 22.4], width=13.4)
    draw_card(15.7, 7.3, 13.4, 14.0, "TWO-STAGE CASCADE DETECTION", "#f0fdf4", "#bbf7d0")

    # Card 3: Downstream Policies (x in [23.2, 35.6], width=12.4)
    draw_card(29.4, 10.9, 12.4, 6.4, "DOWNSTREAM ARBITRAGE POLICIES", "#eff6ff", "#bfdbfe")

    # Card 4: Adversarial Defense (x in [23.2, 35.6], width=12.4)
    draw_card(29.4, 3.9, 12.4, 6.4, "ADVERSARIAL DEFENSE (COMPANION)", "#fff7ed", "#fed7aa")

    # =========================================================================
    # Module 1: Data & Preprocessing Boxes (cx=4.4, w=7.0)
    # =========================================================================
    draw_box(4.4, 11.9, 7.0, 2.0, "4-Year CAISO Telemetry",
             "SP15, NP15, ZP26 + 4 AS\n(32,832 contig. hours)",
             bg_color="#ffffff", edge_color="#0284c7", t_size=6.1, s_size=5.2)
    draw_box(4.4, 8.1, 7.0, 2.0, "Chronological Data Split",
             "Train: 23.7m | Val: 5.9m\nTest 1: 6.0m | Test 2: 15.3m",
             bg_color="#ffffff", edge_color="#64748b", t_size=5.9, s_size=5.1)
    draw_box(4.4, 4.3, 7.0, 2.0, "Causal Trailing Features",
             "Persistence, RoC, Vol., z-score\n(Strictly h \u2264 t, zero leak)",
             bg_color="#ffffff", edge_color="#64748b", t_size=5.9, s_size=5.1)

    # Vertical intra-module arrows
    draw_arrow(4.4, 10.9, 4.4, 9.1)
    draw_arrow(4.4, 7.1, 4.4, 5.3)

    # Clean non-overlapping route from Module 1 to Stage 1:
    # Gap 1 is x in [8.3, 9.0]. We route cleanly along x=8.65.
    draw_line(7.9, 4.3, 8.65, 4.3)
    draw_line(8.65, 4.3, 8.65, 11.9)
    draw_arrow(8.65, 11.9, 9.7, 11.9)

    # =========================================================================
    # Module 2: Detection Pipeline (cx=15.7, card x in [9.0, 22.4])
    # =========================================================================
    # Stage 1: Isolation Forest
    draw_box(15.7, 11.9, 12.0, 1.8, "Stage 1: Isolation Forest Pre-Filter",
             "Causal trailing features \u2192 Top k \u2264 12% candidate hours",
             bg_color="#e0f2fe", edge_color="#0369a1", t_size=6.1, s_size=5.3)

    # Vertical feeder arrows from Stage 1 to 4 Autoencoders
    draw_arrow(11.1, 11.0, 11.1, 10.2)
    draw_arrow(14.2, 11.0, 14.2, 10.2)
    draw_arrow(17.2, 11.0, 17.2, 10.2)
    draw_arrow(20.3, 11.0, 20.3, 10.2)

    # Single-Node Deep Autoencoders (4 models at cy=9.35, h=1.7, w=2.4)
    draw_box(11.1, 9.35, 2.4, 1.7, "VAE", "(8-d latent)",
             bg_color="#ffffff", edge_color="#7570b3", t_size=5.7, s_size=5.0, t_weight="normal")
    draw_box(14.2, 9.35, 2.4, 1.7, "Diffusion", "(DDPM)",
             bg_color="#ffffff", edge_color="#d95f02", t_size=5.7, s_size=5.0, t_weight="normal")
    draw_box(17.2, 9.35, 2.4, 1.7, "GRU-AE", "(32-u, fast)",
             bg_color="#ffffff", edge_color="#059669", t_size=5.7, s_size=5.0, t_weight="bold")
    draw_box(20.3, 9.35, 2.4, 1.7, "LSTM-AE", "(32-u, prim.)",
             bg_color="#ffffff", edge_color="#16a34a", t_size=5.7, s_size=5.0, t_weight="bold")

    # Multi-Node Spatial Models (2 models at cy=6.4, h=1.9, w=5.7)
    # MV-LSTM: cx=12.4 (left=9.55, right=15.25)
    # GNN-AE: cx=19.0 (left=16.15, right=21.85)
    # Gap between them = 16.15 - 15.25 = 0.90!
    draw_box(12.4, 6.4, 5.7, 1.9, "MV-LSTM Control",
             "3-Hub Plain Recurrent Baseline",
             bg_color="#ffffff", edge_color="#2563eb", t_size=5.6, s_size=4.9, t_weight="normal")
    draw_box(19.0, 6.4, 5.7, 1.9, "GNN-AE (Spatial)",
             "3-Hub Attention Graph Topology",
             bg_color="#ffffff", edge_color="#0284c7", t_size=5.6, s_size=4.9, t_weight="bold")

    # Arrows from 4 Autoencoders to 2 Spatial Models (landing cleanly at top edge y=7.35)
    draw_arrow(11.1, 8.5, 11.6, 7.35)
    draw_arrow(14.2, 8.5, 13.3, 7.35)
    draw_arrow(17.2, 8.5, 18.1, 7.35)
    draw_arrow(20.3, 8.5, 19.8, 7.35)

    # Arrows from Spatial Models into 5-Seed Ensemble Box
    draw_arrow(12.4, 5.45, 14.1, 4.0)
    draw_arrow(19.0, 5.45, 17.3, 4.0)

    # 5-Seed Rank Ensemble & Validation Calibration (cy=2.8, h=2.4, w=12.0)
    draw_box(15.7, 2.8, 12.0, 2.4, "5-Seed Rank Ensemble & Validation Calibration",
             "Decoupled RNG seeds {0, 1, 2, 3, 4} | Deterministic CPU\nVal calibration (F\u2081-score maximization) \u2192 Held-out Test",
             bg_color="#dcfce7", edge_color="#15803d", t_size=5.8, s_size=5.1, t_weight="bold")

    # =========================================================================
    # Route from Ensemble to Downstream Streams
    # Gap 2 is x in [22.4, 23.2]. Route along x=22.8.
    # =========================================================================
    draw_line(21.7, 2.8, 22.8, 2.8)
    draw_line(22.8, 2.8, 22.8, 10.4)
    draw_arrow(22.8, 10.4, 23.7, 10.4)
    draw_arrow(22.8, 3.4, 23.7, 3.4)

    # =========================================================================
    # Module 3: Downstream Policies (cx=29.4, w=11.4)
    # =========================================================================
    draw_box(29.4, 12.2, 11.4, 1.45, "Strategy 1: Reactive Arbitrage Dispatch",
             "Peak discharge gating (+0.03% to +1.87% revenue gain)",
             bg_color="#ffffff", edge_color="#64748b", t_size=5.7, s_size=4.9, t_weight="normal")
    draw_box(29.4, 10.4, 11.4, 1.45, "Strategy 2: Directional Spread PnL",
             "Buy-low / Sell-high spread (LSTM: 76.5% win rate)",
             bg_color="#ffffff", edge_color="#64748b", t_size=5.7, s_size=4.9, t_weight="normal")
    draw_box(29.4, 8.6, 11.4, 1.45, "Strategy 3: Tabular Q-Learning (Primary)",
             r"State tuple s = (p_z, a_flag, s_soc) $\rightarrow$ Profit: \$3,090 to \$11,957",
             bg_color="#dbeafe", edge_color="#1d4ed8", t_size=5.7, s_size=4.9, t_weight="bold")

    # =========================================================================
    # Module 4: Adversarial Defense (cx=29.4, w=11.4)
    # =========================================================================
    draw_box(29.4, 5.2, 11.4, 1.45, "Threat Profiles (CAISO SP15 Settlement)",
             "Naive 3\u00d7 Spikes | Adaptive Bumps | Sinusoidal Relay",
             bg_color="#ffffff", edge_color="#ea580c", t_size=5.7, s_size=4.9, t_weight="normal")
    draw_box(29.4, 3.4, 11.4, 1.45, "17 Causal Features + XGBoost Detector",
             "Genuine vs. Synthetic Spike Classifier (AUROC 0.98)",
             bg_color="#ffffff", edge_color="#ea580c", t_size=5.7, s_size=4.9, t_weight="normal")
    draw_box(29.4, 1.6, 11.4, 1.45, "Marginal Break-Even Precision Analysis",
             r"Learned ($p^* = 0.334$, 89% prec.) vs. Naive ($p^* = 1.017$)",
             bg_color="#ffedd5", edge_color="#c2410c", t_size=5.7, s_size=4.9, t_weight="bold")

    fig.tight_layout(pad=0.1)
    os.makedirs("scratch", exist_ok=True)
    out_path = "scratch/test_arch_v2.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {out_path}")

if __name__ == "__main__":
    generate_test_arch()
