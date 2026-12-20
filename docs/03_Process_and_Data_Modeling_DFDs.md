# 03. Flow-Oriented Process & Data Modeling (ER Model, Data Dictionary, DFDs & PSPEC)

> **Course Alignment:** UCS503 Software Engineering (`Slide Set 6: Analysis Modelling` & `Process Modeling and Data Flow Diagrams PDF`)

---

## 1. Data Modeling: Entities, Attributes, Relationships & ER Schema

Per *Slide Set 6 (pp. 8–10)*, structured analysis models system data independently of control flow via Data Objects, Attributes, and Relationships:

```mermaid
erDiagram
    MARKET_HOUR ||--o{ HUB_LMP_RECORD : contains
    MARKET_HOUR ||--o| RESERVE_PRICES : settles
    MARKET_HOUR ||--o| ATTACKED_HOUR : perturbs
    MARKET_HOUR ||--o| CAUSAL_FEATURE_VEC : derives
    CAUSAL_FEATURE_VEC ||--|| CLASSIFIER_DECISION : inputs
    MARKET_HOUR ||--|| DETECTOR_SCORE_VEC : scores
    DETECTOR_SCORE_VEC }o--|| DISPATCH_STATE : conditions
    CLASSIFIER_DECISION ||--|| DISPATCH_STATE : sanitizes
    BATTERY_SPEC ||--o{ DISPATCH_STEP : constrains
    DISPATCH_STATE ||--|| DISPATCH_STEP : selects
    DISPATCH_STEP ||--o| BENCHMARK_RUN : aggregates
```

### 1.1 Data Dictionary (Exact Repository Schema Mapping)
| Data Object / Store | Implementation Type | Primary Fields & Units | Cardinality / Scope |
|---|---|---|---|
| **D1: Partitioned Market Cache** | `data_cache/merged_df_clean.csv.gz` + `load_hourly()` / `load_unified_data()` | `datetime` (Timestamp PT), `SP15` (`$/MWh` 3-hub mean), `NP15`, `SP15_node`, `ZP26`, `RegUp`, `RegDown`, `Spin`, `NonSpin` (`$/MW`), `obs_mask`, `tr_mask`, `va_mask`, `te_mask` | `27,840` hours (`17,280` Train, `4,344` Val, `6,216` Test) |
| **Causal Feature Frame** | `pd.DataFrame` (`src/features.py`: `FEATURE_COLS`) | `f_robust_z`, `f_med24_ratio`, `f_med168_ratio`, `f_tod_diff`, `f_roc1`, `f_roc2`, `f_persist6`, `f_run_len`, `f_vol_ratio`, `f_rank168`, `f_hr_sin`, `f_hr_cos`, `f_dow_sin`, `f_dow_cos`, `f_vae_score`, `f_iso_score`, `f_lof_score` | `17` causal float columns per hour |
| **D2: Calibrated Classifier & Thresholds** | `ClassifierResult` (`src/classify.py`) | `model` (`XGBClassifier`), `threshold` ($F_1$-optimal), `thr_cons` (`99%` val precision), `p_synthetic` (`[0, 1]`), `feature_importance` | `1` fitted model per scenario & seed |
| **D3: Detector Bundle & Ranks** | `DetectorBundle` / `run_unified_benchmark.py` | `vae_score`, `iso_score`, `lof_score`, `gru_score`, `lstm_score`, `ddpm_score`, `mv_lstm_score`, `gnn_score`, `causal_rank` $\in [0,1]$, `val_budget` | `5` seeds per detector family; `24-h` block alignment |
| **D4: Fitted Q-Table** | `np.ndarray` (`run_unified_benchmark.py`: `train_tabular_q`) | Dimensions `(10, 5, 5, 3)` representing `(p_z, a_flag, s_soc, action)` | `250` discrete states $\times 3$ actions |
| **D5: Dispatch Logs & Artifacts** | `artifacts_v3/clean_results.json`, `adv_results.json` | `p_dis`, `p_ch`, `soc`, `res_regup`, `res_regdown`, `res_spin`, `res_nonspin`, `total_value`, `efcs`, `saved_per_tp`, `lost_per_fp`, `breakeven_p`, `transfer_rows` | Full summary JSONs backing all tables & figures |

---

## 2. Context Diagram (Level-0 DFD)

![Context Diagram (Level-0 DFD)](diagrams/dfd_level0_context.png)

### Context Diagram Scope
- **Single System Process:** `Process 0: Anomaly-Aware BESS Arbitrage & Telemetry Defense System`.
- **Four Noun-Phrase External Entities:** `CAISO OASIS Market Feed`, `Research Operator / Market Trader`, `Adversarial Threat Scenario Simulator`, and `BESS Plant & BMS / Reserve Settler`.
- **Seven Boundary Flows (`DF-01`–`DF-07`):**
  - **Inputs:** `DF-01` (DAM LMPs & 4 AS Clearing Prices), `DF-03` (Synthetic FDI Attack Vectors), `DF-04` (Physical Config `10MW/10MWh`, Seeds, Flag Budgets & Scenario Selection), `DF-07` (Updated Stored Energy $E_{t+1}$ & Realized Step Revenue $r_t$).
  - **Outputs:** `DF-02` (Historical Refresh Query Range), `DF-05` (Profit & EFC Reports, AUROC / $p^*$ Metrics, Artifacts JSON & 600-DPI Plots), `DF-06` (Feasible Dispatch Power $P_{\text{dis}}, P_{\text{ch}}$ & 4-Product AS Capacities).

---

## 3. Level-1 Data Flow Diagram

![Level-1 DFD](diagrams/dfd_level1_system.png)

### Level-1 Processes (Verb Phrases) & Data Stores (Noun Phrases)
1. **`1.0` Ingest, Align & Partition CAISO Data:** Queries CAISO OASIS (`DF-02`), ingests raw LMP & AS streams (`DF-01`), aligns Pacific Time intervals, and populates `D1` with chronological `tr_mask`, `va_mask`, `te_mask`.
2. **`2.0` Screen Telemetry & Sanitize Prices (XGBoost):** Reads clean partitions (`D1`), incoming spoofed feeds (`5.0`), and calibrated weights (`D2`), producing sanitized price feeds $\tilde{p}_t$ and saving updated weights back to `D2`.
3. **`3.0` Score 24-h Market Blocks (GRU-AE & Baselines):** Reads normalized 24-h DAM blocks (`D1`) and verified feeds (`2.0`), updates 5-seed weights & CDF ranks in `D3`, and emits anomaly rank $a_{\text{flag}} \in \{0..4\}$ to `4.0` and ROC/reconstruction metrics to `6.0`.
4. **`4.0` Optimize Dispatch & Co-Optimize Reserves:** Consumes operator hyperparameters (`DF-04`), sanitized prices (`2.0`), and $a_{\text{flag}}$ (`3.0`), interacts with Q-table `D4`, enforces BESS limits (`DF-06`, `DF-07`), and logs realized revenue/EFCs into `D5`.
5. **`5.0` Inject Synthetic Spoofing Profiles:** Reads clean SP15 base series (`D1`) and adversarial profile configs (`DF-03`), injecting Naive pulses, Adaptive ramps, or Sinusoidal waves into `2.0`.
6. **`6.0` Evaluate Economics & Generate Plots / Reports:** Reads detector metrics (`3.0`) and experiment traces (`D5`), producing final reports and 600-DPI figures (`DF-05`).

---

## 4. Level-2 Decomposition (Processes `2.0` & `4.0`)

![Level-2 DFD Decomposition](diagrams/dfd_level2_defense_dispatch.png)

- **Decomposition of Process `2.0`:** Splits telemetry defense into `2.1 Build 17 Causal Features`, `2.2 Score Stage-1 Bundle (VAE+iForest+LOF)`, `2.3 Classify & Calibrate XGBoost Precision` (reading/writing `D2`), and `2.4 Replace Flagged Price w/ Causal Expectation` ($\tilde{p}_t$).
- **Decomposition of Process `4.0`:** Splits control into `4.1 Discretize State Space (p_z, a_flag, s_soc)`, `4.2 Select Policy Action` (Q-table `D4` / Rolling LP / Heuristic), `4.3 Enforce Converter & SoC Power Clipping`, and `4.4 Allocate 4-Product CAISO AS Reserves` (logging to `D5` and emitting `DF-06`).

---

## 5. DFD Balancing Verification & Rules A–T Audit

### 5.1 Level-0 <-> Level-1 <-> Level-2 Conservation Check
| Flow ID | Flow Name | Level-0 Endpoint | Level-1 Endpoint | Level-2 Endpoint | Status |
|---|---|---|---|---|---|
| `DF-01` | Raw LMP & 4 AS Prices | Entity CAISO -> `P0` | Entity CAISO -> `1.0` | *(Unchanged in 1.0)* | **Balanced** |
| `DF-02` | Historical Refresh Query | `P0` -> Entity CAISO | `1.0` -> Entity CAISO | *(Unchanged in 1.0)* | **Balanced** |
| `DF-03` | Attack Spec & Seed | Entity Simulator -> `P0` | Entity Simulator -> `5.0` | *(Feeds `5.0` -> `2.1`)* | **Balanced** |
| `DF-04` | Specs & Hyperparameters | Entity Operator -> `P0` | Entity Operator -> `D1` & `4.0` | *(Enters `4.1`/`4.2`)* | **Balanced** |
| `DF-05` | Reports & 600-DPI Figures | `P0` -> Entity Operator | `6.0` -> Entity Operator | *(Unchanged in 6.0)* | **Balanced** |
| `DF-06` | Feasible Power & AS Cmds | `P0` -> Entity BESS Plant | `4.0` -> Entity BESS Plant | `4.4` -> Entity BESS Plant | **Balanced** |
| `DF-07` | Realized SoC & Revenue | Entity BESS -> `P0` | Entity BESS -> `4.0` | *(Updates `4.3`/`D5`)* | **Balanced** |

### 5.2 Course DFD Rules A–T Compliance Audit (*Process Modeling PDF, pp. 18–26*)
- **Rules A & B (No Miracles / No Black Holes):** Every process (`0`, `1.0`–`6.0`, `2.1`–`2.4`, `4.1`–`4.4`) has at least one input flow and at least one output flow.
- **Rules C, G, I, P (Naming Grammar):** Processes `1.0`–`6.0` use verb phrases; Entities (`CAISO OASIS Market Feed`), Data Stores (`D1`–`D5`), and Data Flows use descriptive noun phrases.
- **Rules D, E, F, H (Store/External Topology):** Zero direct store-to-store edges (`D1`–`D5`), zero source-to-store links bypassing processes, zero store-to-sink links bypassing processes, and zero direct source-to-sink links.
- **Rules J–Q (Unidirectional Arrows & Composite Splits):** All flows are strictly unidirectional (`DF-01`..`DF-07`); composite data streams entering `2.0` and `4.0` split deterministically into exact leaf flows at Level-2 without ungrounded data injection.

---

## 6. Process Specifications (`PSPEC`) for Leaf Processes

- **PSPEC `1.0` (`Ingest, Align & Partition`):** Convert UTC OASIS index to `America/Los_Angeles`; compute 3-hub hourly mean `SP15`; enforce continuous hourly grid up to `2026-03-16 23:00`; interpolate internal gaps (`<= 72 h` Val, `<= 24 h` Test); emit disjoint masks `tr_mask (< 2025-01-01)`, `va_mask (2025-01-01..2025-06-30)`, `te_mask (>= 2025-07-01)`.
- **PSPEC `2.1`–`2.4` (`Telemetry Defense`):** Build `17` causal features (`<= t`); fit Stage-1 `VAE` + `iForest` + `LOF` normalized via `TrainStats`; select `12%` validation budget; train `XGBClassifier` on flagged `TRAIN` rows; compute $F_1$-optimal and `99%`-precision validation thresholds (`conservative_threshold`); apply $\tilde{p}_t = (1-\hat{y}_t)p_t^{\text{obs}} + \hat{y}_t p_t^{\text{exp}}$.
- **PSPEC `3.0` (`Score 24-h Market Blocks`):** Slice train-normalized price vectors into midnight-aligned `(B, 24, 1)` blocks; train 5-seed `GRUAutoencoder` (`hidden=32, latent=4, Adam lr=1e-3, wd=1e-3, 35 epochs`); compute block MSE residuals; map onto `[0, 1]` via `causal_rank(raw, tr_mask)`; bin uniformly into $a_{\text{flag}} \in \{0..4\}$.
- **PSPEC `4.1`–`4.4` (`Dispatch & Reserve Co-Optimization`):** Lookup greedy action $a_t = \arg\max_a Q(s_t, a)$ (or solve 24-h `linprog` in Rolling LP mode); enforce $P^{\text{dis}} \le \min(P_{\max}, \eta_{\text{dis}} E_t/\Delta t)$ and $P^{\text{ch}} \le \min(P_{\max}, (C-E_t)/(\eta_{\text{ch}}\Delta t))$; update $E_{t+1}$; assign remaining upward headroom to $\max(p_t^{\text{ru}}, p_t^{\text{sp}})$ and NonSpin, downward headroom to RegDown; credit realized settlement revenue using true unperturbed prices `p_true[t]`.
- **PSPEC `5.0` (`Synthetic Attack Injection`):** Sample periodic starting indices via deterministic RNG `default_rng(seed)`; inject Naive `3.0x` square pulses, Adaptive raised-cosine ramps (`1 - cos(2t)`), or Sinusoidal tapered oscillations (`sin * sin_taper`) into observed feeds while returning unmodified `mask` labels for verification.
- **PSPEC `6.0` (`Economic Evaluation & Reporting`):** Aggregate 5-seed distributions (`bootstrap_ci`, Welch's $t$, Mann–Whitney $U$, $F$-test), compute damage/recovery Eq. `(13)`–`(14)` and break-even $p^*$, write `artifacts_v3/*.json`, and render 600-DPI PNGs via `scripts/regenerate_unified_figures.py`.
