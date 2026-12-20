# Video Recording Script & Cue Sheet (1:30 Target)

**Presenter:** Keshav Aggarwal  
**Project:** *Anomaly-Aware Battery Energy Arbitrage Using Recurrent Autoencoders and Q-Learning*  
**Target Duration:** **1 min 25 sec – 1 min 30 sec** (~184 spoken words at a calm, formal 135–145 WPM pace)

---

## Pre-Recording Setup (Open These 7 Tabs Left-to-Right in `BSOEA`)

1. `figs/architecture.png`
2. `src/features.py` *(scroll to line 32)*
3. `scripts/run_unified_benchmark.py` *(start at line 127)*
4. `figs/roc_curves.png`
5. `figs/profit_comparison.png`
6. `figs/breakeven_tradeoff.png`
7. `figs/transfer_heatmap.png`

*(Press `Ctrl+PageDown` or click the next tab on cue. Do not run `run_unified_benchmark.py` live during the 90-second video.)*

---

## Timestamped Cue Sheet & Exact Narration

### 0:00 – 0:15 | Architecture Diagram
- **Open:** `BSOEA/figs/architecture.png`
- **Point on Screen:** Sweep your cursor across the 5 colored boxes left to right.
- **Say:**
  > "Hello, I am Keshav Aggarwal, presenting *Anomaly-Aware Battery Energy Arbitrage*. As shown in this architecture diagram, the pipeline separates five stages: CAISO telemetry, XGBoost screening, GRU-AE scoring, tabular Q-learning, and physical battery limits."

---

### 0:15 – 0:25 | Coding Part 1: Causal Features
- **Open:** `BSOEA/src/features.py` *(lines 32–50, 64–145)*
- **Point on Screen:** Show `FEATURE_COLS`, `build_causal_features`, and `expected_price_causal`.
- **Say:**
  > "In `src/features.py`, `build_causal_features` computes seventeen causal features from past prices only, while `expected_price_causal` gives a fallback price."

---

### 0:25 – 0:42 | Coding Part 2: Core Pipeline & Co-Optimization
- **Open:** `BSOEA/scripts/run_unified_benchmark.py`
- **Point on Screen (`Ctrl+G`):** Line **127** (`GRUAutoencoder`) → Line **583** (`train_tabular_q`) → Line **375** (`allocate_hourly_reserves_exact`).
- **Say:**
  > "In `scripts/run_unified_benchmark.py`, `GRUAutoencoder` scores twenty-four-hour blocks using `causal_rank`. Next, `train_tabular_q` updates our two-hundred-fifty-state Q-table, while `allocate_hourly_reserves_exact` co-optimizes energy and four ancillary reserves."

---

### 0:42 – 0:55 | Results Diagram 1: ROC Curves
- **Open:** `BSOEA/figs/roc_curves.png`
- **Point on Screen:** Point to the solid blue `GRU-AE (0.978)` curve, the zoomed `FPR <= 0.12` box, and the lower curves (`iForest`, `VAE`, `DDPM`).
- **Say:**
  > "In this ROC diagram, the blue GRU-AE curve reaches zero-point-nine-seven-eight AUROC—rising steeply in the zoomed inset—clearly outperforming iForest, VAE, and DDPM."

---

### 0:55 – 1:11 | Results Diagram 2: Profit Comparison
- **Open:** `BSOEA/figs/profit_comparison.png`
- **Point on Screen:** Left panel (`Q + GRU-AE $12,135±450` vs. `Q Uncond. $6,930±2,645`), then right panel (`GRU-AE 78.1%` win rate).
- **Say:**
  > "In the left profit chart, GRU-AE raises Q-learning profit seventy-five percent to twelve thousand one hundred thirty-five dollars, with an eighty-three percent smaller error bar. On the right, it reaches a seventy-eight percent win rate."

---

### 1:11 – 1:30 | Results Diagrams 3 & 4: Break-Even & Transfer Heatmaps
- **Open:** `BSOEA/figs/breakeven_tradeoff.png` → switch at **1:20** to `BSOEA/figs/transfer_heatmap.png`
- **Point on Screen:** Blue `XGBoost` line vs. red dashed `Robust-Z` line in `(a)`, then the red `-25.9%` cell (`Naive` row, `Adapt.` column) in the transfer heatmap.
- **Say:**
  > "In the break-even diagram, the blue XGBoost line stays profitable above required precision, while the red z-score line loses money. Finally, the red cell in this transfer heatmap shows minus twenty-five point nine percent recovery on unseen adaptive ramps. Thank you."

---

## Quick Reference Card (Key Verified Numbers)

| Metric | Value | Source File |
|---|---|---|
| Dataset / Primary Test Window | 27,840 h total / 6,216 h test (Jul 2025–Mar 2026) | `artifacts_v3/clean_results.json` |
| Battery Spec | 10 MW / 10 MWh, `eta = sqrt(0.80)` (80% round-trip) | `scripts/run_unified_benchmark.py` |
| GRU-AE Detection | 0.978 AUROC, 100.0% proxy precision (32 alerts @ 0.5%) | `artifacts_v3/clean_results.json` |
| Energy-Only Q+GRU-AE | `$12,135 ± $450` (+75.1% profit, −83.0% SD, −24.0% EFCs vs. Uncond. Q) | `artifacts_v3/clean_results.json` |
| 4-Product Co-Opt Q+GRU-AE | `$322,137 ± $6,266` (+17.0% vs. Heuristic `$275,280`) | `artifacts_v3/clean_results.json` |
| LP Break-Even Precision | XGBoost `p = 0.837 > p* = 0.513`; `|z|>k` `p = 0.790 < p* = 0.952` | `artifacts_v3/adv_results.json` |
| Naive -> Adaptive LP Transfer | −25.9% recovery (0.931 AUROC, 1.000 prec, 0.358 recall) | `artifacts_v3/adv_results.json` |
