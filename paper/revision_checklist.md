# Revision Checklist — Anomaly-Aware Battery Energy Arbitrage Using Recurrent Autoencoders and Q-Learning

Target manuscript: [`paper/FINAL.tex`](FINAL.tex)  
Figure generation script: [`scripts/regenerate_unified_figures.py`](../scripts/regenerate_unified_figures.py)

---

## 1. Priority Revisions

1. **Clarify the two detection tasks (pp. 1–3)**
   - Explain early (in Section I before the contributions list, and consistently in the Abstract and Section III-A) that:
     - **XGBoost** screens incoming price telemetry for spoofing/FDI before dispatch,
     - the **GRU autoencoder (GRU-AE)** scores unusual market price patterns, and
     - **tabular Q-learning** uses the resulting anomaly-conditioned state to dispatch the battery.
   - Use these exact terms in Figure 1 (`architecture.png`).

2. **Name the baseline beside each headline result (pp. 1, 6–9)**
   - **+75.1% profit gain**: explicitly state it is relative to **unconditioned tabular Q-learning** (`$6,930` to `$12,135`) in **energy-only arbitrage**, while noting that other energy-only strategies in Table II achieve higher profits (e.g., 24-hour Rolling LP at `$48,135`, static quantile heuristic at `$18,130`, and Q+iForest at `$16,609`).
   - **+17.0% profit gain**: explicitly state it is relative to the **co-optimized quantile heuristic** (`$275,280` vs. `$322,137`) when **four-product ancillary reserve services** are included (and note unconditioned Q-learning co-optimization mean `$323,502 ± $12,755` vs. Q+GRU-AE `$322,137 ± $6,266`, a `50.9%` reduction in cross-seed SD).
   - State the exact comparator and revenue scope alongside every headline percentage across the Abstract, Contributions, Results, Discussion, Conclusion, and figure captions.

3. **Qualify "100.0% precision" on first use (pp. 1, 5–6, 9)**
   - Replace "GRU-AE ensemble classifier" in the Abstract with "5-seed GRU-AE anomaly detector ensemble" so readers do not confuse it with the XGBoost telemetry classifier.
   - Qualify "100.0% precision" on first use in the Abstract, Results, and Conclusion as precision measured **against the statistical proxy labels** (`234` extreme-price flags in the `6,216 h` Primary Test Window) at the reported operating point.
   - Report the corresponding alert count and flag budget in the Results (`32` alerts at a `0.5%` flag budget under $F_1$-optimal validation selection; `19` alerts at the `0.3%` profit-recalibrated budget, both `100.0%` precision vs. statistical proxy labels).

4. **Restructure the results and trim repetition (pp. 5–9)**
   - Organize Section V (Experimental Results) into four clear subsections:
     - **V-A. Detector Benchmarking** (ROC curves, AUROC, `0.5%` / `32`-alert and `0.3%` / `19`-alert operating points, test timeline, and per-detector directional spread comparison)
     - **V-B. Energy-Only Arbitrage and Cycling Results** (Table II dispatch strategies, Q-learning state ablation, EFC cycling reduction, DQN comparison)
     - **V-C. Ancillary Reserve Co-Optimization Results** (four-product AS allocation and revenue breakdown, `+17.0%` over co-optimized quantile heuristic, EFC and SD reductions)
     - **V-D. Telemetry Defense, Break-Even Precision, and Cross-Attack Transfer** (adversarial spoofing recovery in Table IV, break-even precision in Table V and Fig. 6, and cross-attack transfer in Table VI and Fig. 7)
   - Use Section VI (Discussion) to explain mechanism and trade-offs rather than repeating raw headline statistics.
   - In Section VII (Conclusion), state the main finding cleanly and highlight the limitation on transfer between attack scenarios.

---

## 2. Grammar, Wording, and Terminology Standardization

| Location | Current wording | Revised wording |
|---|---|---|
| Abstract, p. 1 | "ensure that the stored energy lasts during scarce scenarios" | "preserve stored energy for periods of electricity scarcity" |
| Abstract, p. 1 | "pre-execution sanitation of feeds using a calibration of an economical classifier" | "screening and correction of price telemetry before dispatch using a calibrated classifier" |
| Introduction, p. 1 | "drives down locational marginal prices (LMPs) into the zone of negativity" | "can drive locational marginal prices (LMPs) below zero" |
| Contribution 2, p. 1 | "more profitable by \$12,135 (\$6,930 to \$12,135; +75.1\%)" | "increased test profit from \$6,930 to \$12,135, a gain of \$5,205 (75.1\%)" |
| Section III-B, p. 3 | "Operational variables assess a power plant with the parameters..." | "We evaluate a battery rated at 10 MW and 10 MWh..." |
| Section V (now V-B), p. 6 | "the cross-seed standard deviation is minimized to 83.0\%" | "the standard deviation across seeds fell by 83.0\%, from \$2,645 to \$450" |
| Section V (now V-D), pp. 7–8 | "losing -\$16.41/h" | "incurring a loss of \$16.41/h" |
| Figure 7 caption, p. 8 | "defender trained naively on adaptive ramps" | "classifier trained on naive attacks and tested on adaptive ramps" |

### Consistency Standards
- **Test set name**: Standardize on **Primary Test Window** (replacing "Primary Testing Period", "Primary Test Period").
- **LP controller name**: Standardize on **Rolling LP** (replacing "Rolling-LP").
- **Break-even spelling**: Standardize on **break-even** / **Break-Even** (replacing "breakeven" / "Breakeven").
- **24-hour vs. 24 h**: Use **24 h** as a quantity (e.g., "blocks of 24 h", "over 24 h") and **24-hour** as an adjective (e.g., "24-hour Rolling LP", "24-hour DAM blocks", "24-hour directional spread", "24-hour lookahead").

---

## 3. Figures and Tables

1. **Figures 1 and 2 (p. 3)**
   - Reorder so **Figure 1** (`architecture.png`) appears **before Figure 2** (`clean_soc.png`) in the compiled PDF.
   - Simplify **Figure 1** to the five-step data-to-dispatch path using the exact roles (CAISO telemetry -> XGBoost telemetry screening -> GRU-AE market pattern scoring -> Tabular Q-learning dispatch -> Feasible BESS & reserve allocation) and move benchmark scores into Results.
   - In **Figure 2**, label the y-axis **Stored energy (MWh)** (since the plotted quantity is `0–10 MWh`) and use more distinct line styles/widths for overlapping traces.

2. **Figures 3 and 4 (pp. 5–6)**
   - In **Figure 3** (`roc_curves.png`), enlarge the low-FPR inset and legend, and distinguish the strongest curves (`GRU-AE`, `LSTM-AE`, `MV-LSTM`, `GNN-AE`) by distinct line styles as well as color.
   - In **Figure 4** (`test_timeline.png`), replace the overlapping main-plot markers + tiny inset with smaller markers, a dedicated **separate event strip** comparing reference proxy flags (`234 h`) vs. GRU-AE alerts (`32 h`), and a dedicated **zoomed second panel** for the August 2025 peak (`$107.43/MWh`).

3. **Figure 5 (p. 7)**
   - In **Panel (a)**, clarify which bars are deterministic single runs (`Rolling LP`, `Heuristic`) vs. five-seed stochastic RL runs (`mean ± SD, n = 5`).
   - In **Panel (b)**, replace the dual y-axis (`twinx`) plot with **two vertically aligned sub-panels** for spread PnL (`$`) and win rate (`%`), and explicitly define the parenthetical counts as the **number of trades**.

4. **Figures 6 and 7 (pp. 7–8)**
   - In **Figure 6** (`breakeven_tradeoff.png`), specify that the plotted precision values come from the **validation $F_1$-optimal XGBoost operating threshold** (aggregate `p = 0.837`; per-attack `0.92`, `0.87`, `0.72`), distinguishing it from the conservative `99%` validation-precision threshold in Table IV (`93.7%–99.4%`).
   - In **Figure 7** (`transfer_heatmap.png`), add explicit **colorbars** to both panels, use a **zero-centered diverging color scale** for LP recovery (`%`), explain the parenthetical cross-seed SD values rounded to the nearest integer percentage point, and fix the caption's training-to-test direction (`classifier trained on naive attacks and tested on adaptive ramps`).

5. **Tables II, III, IV, and VI (pp. 6–8)**
   - **Table II**: Remove the spread-trade row so spread-trade profit, trade count, and win rate live cleanly in **Table III** (with separate columns for `Trades` and `Win (%)`).
   - **Table IV**: Separate **damage** and **recovery** into distinct columns for both Rolling LP and Q+GRU-AE, and expand `F1 / Con. / Or.` in the table note.
   - **Table VI**: Use **`Recall`** and **`LP Recovery (%)`** as distinct column labels.
