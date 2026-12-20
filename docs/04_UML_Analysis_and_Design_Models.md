# 04. UML Analysis & Design Models

> **Course Alignment:** UCS503 Software Engineering & PSC292 Engineering Design Project  
> (`Slide Sets 6, 7, 9`, `UML Class Diagrams`, `Case Study - Usecase & Swimlane PDF`)

---

## 1. Use Case Modeling & Formal Specifications

### 1.1 The Four Actor Categories (*Slide Set 7, p. 14*)
| Category | Actor Name | Responsibility & System Interaction |
|---|---|---|
| **Primary Actor** | `Energy Trader / Researcher` | Configures BESS parameters/seeds, runs clean & adversarial dispatch benchmarks, inspects 600-DPI economic & transfer diagnostics. |
| **Secondary Actor** | `Test / Pipeline Engineer` | Executes unit/invariant guardrail suite (`tests/test_pipeline.py`), verifies code compilation (`compileall`), maintains modular `src/` packages. |
| **External System** | `CAISO OASIS Market API` | Serves public DAM multi-hub LMP (`SP15`, `NP15`, `ZP26`) and 4-product ancillary service prices (`RegUp`, `RegDown`, `Spin`, `NonSpin`). |
| **External System** | `PyTorch & SciPy HiGHS Solvers` | Executes neural sequence autoencoders (`GRU-AE`, `LSTM-AE`, `VAE`, `DDPM`, `GNN-AE`) and `linprog` 24-h Rolling LP solves. |
| **External Hardware** | `BESS Plant & BMS Hardware` | Physical `10 MW / 10 MWh` battery unit ($\eta_{\text{rt}}=80\%$) receiving feasible charge/discharge/reserve setpoints and reporting updated SoC $E_{t+1}$. |

### 1.2 UML Use Case Diagram
> **Course Notation Check (*Slide Set 7, pp. 17–18, 27*):** `<<includes>>` arrows point strictly **toward the secondary (included) use case**, whereas `<<extends>>` arrows point strictly **toward the primary (base) use case**.

![UML Use Case Diagram](diagrams/uml_usecase.png)

### 1.3 Formal Use Case Specifications (`AA / SR / SA` Template, *Slide Set 7, pp. 21–26*)

#### `UC-1`: Ingest & Partition CAISO LMP / AS Data
- **Actors:** `Energy Trader / Researcher` (Primary), `CAISO OASIS Market API` (External System)
- **Preconditions:** Network connectivity available (if `--refresh`) OR local cache `data_cache/merged_df_clean.csv.gz` exists.
- **Purpose:** Build a clean, continuous Pacific Time hourly market table with disjoint chronological split masks.
- **Normal Scenario:**
  1. **(AA)** Operator invokes `pull_prices.py --refresh` or loads `src/data.py:load_hourly()`.
  2. **(SR)** System requests DAM LMPs (`SP15`, `NP15`, `ZP26`) and 4 AS reserve prices from CAISO OASIS in 31-day/14-day chunks.
  3. **(SA)** System converts UTC timestamps to `America/Los_Angeles`, truncates before the 4,464 h post-Mar. 2026 outage (`2026-03-16 23:00`), linearly interpolates internal gaps, and emits `tr_mask` (`17,280 h`), `va_mask` (`4,344 h`), and `te_mask` (`6,216 h`).
- **Alternative Flow:** `1a.` Local cache already exists -> System skips OASIS download and loads gzip CSV offline.
- **Exceptional Flow:** `2a.` OASIS returns XML error or rate limit -> System retries with exponential backoff (`sleep * attempt`) and raises descriptive `RuntimeError` if empty.
- **Postconditions:** Continuous `27,840`-hour DataFrame ready for feature extraction and modeling.

#### `UC-2`: Score Market Blocks via Sequence Autoencoders *(Includes `UC-3`)*
- **Actors:** `Energy Trader / Researcher` (Primary), `PyTorch Solvers` (External System)
- **Preconditions:** Clean or sanitized hourly telemetry and `tr_mask` / `va_mask` are available.
- **Normal Scenario:**
  1. **(AA)** Operator initiates Stage-1/deep sequence scoring across seeds `0..4`.
  2. **(SA)** *Includes `UC-3` (`Extract 17 Causal Features`)* for statistical baselines and feature-based screening.
  3. **(SA)** System slices training-normalized prices into midnight-aligned `(B, 24, 1)` blocks (`make_dam_blocks`), trains `GRUAutoencoder` (`hidden=32, latent=4`, `35` epochs), and computes MSE residuals.
  4. **(SR)** System maps residuals into `[0, 1]` via `causal_rank(raw, tr_mask)`, tunes validation flag budget (`0.5%` = `32` alerts on Primary Test Window), and returns AUROC (`0.978`) and discretized $a_{\text{flag}} \in \{0..4\}$.
- **Alternative Flow:** `3a.` Multi-hub mode (`MV-LSTM`, `GNN-AE`) -> System extracts aligned `[NP15, SP15_node, ZP26]` 3-node windows (`gat1`, `gat2`).
- **Postconditions:** Strictly causal anomaly ranks saved in memory and `artifacts_v3/clean_results.json`.

#### `UC-4`: Execute Anomaly-Aware Q-Dispatch *(Includes `UC-7`; Extended by `UC-5`, `UC-6`)*
- **Actors:** `Energy Trader / Researcher` (Primary), `PyTorch & HiGHS Solvers` (External System), `BESS Plant & BMS` (External Hardware)
- **Preconditions:** Causal price states `p_z`, GRU-AE rank `a_flag`, and battery initial energy $E_0 = 5.0\text{ MWh}$ initialized.
- **Normal Scenario:**
  1. **(AA)** Operator runs `run_unified_benchmark.py --stage clean` (or `--stage all`).
  2. **(SA)** *(Extension Point `UC-5`:)* If telemetry spoofing defense is enabled and XGBoost predicts $\hat{y}_t \ge \text{thr}_{\text{cons}}$, raw observed price $p_t^{\text{obs}}$ is sanitized to $\tilde{p}_t = p_t^{\text{exp}}$ before state binning.
  3. **(SA)** Controller maps $(p_z, a_{\text{flag}}, s_{\text{soc}})$ across `250` states and updates/queries greedy action $a_t \in \{-10, 0, +10\}\text{ MW}$ ($\alpha=0.15, \gamma=0.95$).
  4. **(SA)** *Includes `UC-7` (`Enforce Physical Power & SoC Clipping`)* via `simulate_step_clip`, ensuring $P^{\text{dis}} \le \min(10, \eta E_t/\Delta t)$ and $0 \le E_{t+1} \le 10\text{ MWh}$.
  5. **(SA)** *(Extension Point `UC-6`:)* If 4-product reserves enabled, `allocate_hourly_reserves_exact` assigns remaining converter & energy headroom to `RegUp`, `RegDown`, `Spin`, and `NonSpin`.
  6. **(SR)** System settles step profit against unperturbed `p_true`, logs EFC wear, and reports `$12,135 ± $450` energy-only (`$322,137 ± $6,266` co-opted).
- **Alternative Flow:** `3a.` Deterministic Rolling LP mode -> System invokes `scipy.optimize.linprog` (`highs`) over causal `24-h` lookahead windows yielding `$48,135` energy-only (`$391,849` co-opted).
- **Postconditions:** Physical bounds verified (`[0, 10] MWh`), test metrics written to `artifacts_v3/`.

#### `UC-8`: Benchmark Attacks, Break-Even Precision $p^*$ & Transfer Matrix
- **Actors:** `Energy Trader / Researcher`, `Test / Pipeline Engineer`, `HiGHS Solvers`
- **Preconditions:** Disjoint split masks verified; `ATTACKS` registry loaded (`naive`, `adaptive`, `sinusoidal`).
- **Normal Scenario:**
  1. **(AA)** Operator triggers adversarial stage (`run_unified_benchmark.py --stage adv`, `run_breakeven.py`, `run_transfer.py`).
  2. **(SA)** System injects deterministic seed-indexed attacks into observed feeds while holding true settlement prices intact (`p_true`).
  3. **(SA)** System runs TP-only and FP-only counterfactual ablations on Rolling LP (`$/TP = +$19.58/h`, `$/FP = -$16.41/h` for XGBoost vs. `-$271.62/h` for `|z|>k`) and evaluates all `12` cross-attack `(source -> target)` pairs across Seeds `0..4`.
  4. **(SR)** System reports break-even $\bar{p}^*=0.513 < 0.837$ (XGBoost adds value) vs. $0.952 > 0.790$ (`|z|>k` loses value), `+56.3%` LP / `+79.6%` Q-learning sinusoidal recovery, and `-25.9%` Naive -> Adaptive negative LP transfer.
- **Postconditions:** Complete adversarial breakdown written to `artifacts_v3/adv_results.json`.

---

## 2. Activity & Swimlane Diagram (*Slide Set 7, pp. 29–38*)

> **UML 2 Compliance:** Rounded rectangles represent actions; **separate Decision and Merge diamonds** enforce structured branching (*Slide Set 7, p. 32*); **Fork and Join bars** synchronize parallel feature logging and 24-h GRU-AE inference across 4 object swimlanes.

![UML Activity Diagram with Swimlanes](diagrams/uml_activity_swimlane.png)

---

## 3. Structural Modeling: CRC Cards, Package & Class Diagrams

### 3.1 Class–Responsibility–Collaborators (CRC) Cards (*Slide Set 9, p. 10*)
| Class Name | Responsibilities | Collaborators |
|---|---|---|
| **`MarketDataset`** | Load compressed CAISO hourly LMP & AS cache; align Pacific Time intervals; generate disjoint `tr_mask`, `va_mask`, `te_mask`. | `TelemetryDefense`, `SequenceDetector`, `AttackInjector` |
| **`TelemetryDefense`** | Assemble `17` causal features (`<=t`); merge Stage-1 scores (`VAE`, `iForest`, `LOF`); train `XGBClassifier`; calibrate `99%` val threshold; sanitize flagged prices. | `MarketDataset`, `SequenceDetector`, `DispatchController` |
| **`SequenceDetector`** (`GRUAutoencoder`, `LSTMAutoencoder`, `VAEModel`, `DDPMDetector`, `GNNAutoencoder`) | Reconstruct `24-h` normalized price blocks; rank MSE residuals via causal training CDF (`causal_rank`); discretize into $a_{\text{flag}} \in \{0..4\}$. | `MarketDataset`, `TelemetryDefense`, `DispatchController` |
| **`AttackInjector`** | Generate reproducible `Naive`, `Adaptive`, and `Sinusoidal` telemetry spoofing vectors; compute honest ground-truth attack masks. | `MarketDataset`, `AttackFamily` |
| **`DispatchController`** | Execute Tabular Q-Learning (`250` states), `24-h Rolling LP` (`HiGHS`), Heuristic, or DQN; co-optimize `RegUp`, `RegDown`, `Spin`, `NonSpin`. | `TelemetryDefense`, `SequenceDetector`, `BatteryPhysics`, `DispatchAction` |
| **`BatteryPhysics`** | Clip charge/discharge commands to physical power ($10\text{ MW}$) and stored energy ($[0, 10]\text{ MWh}$) under $\eta_{\text{ch}}, \eta_{\text{dis}}$; compute net arbitrage step reward $r_t$. | `DispatchController`, `DispatchAction` |

### 3.2 UML Class & Package Diagram (*UML Class Diagrams PDF*)
Includes explicit visibility (`+` public, `-` private, `#` protected), typed attributes with multiplicities (`[27840]`, `[250, 3]`) and defaults, operation parameter directions (`in`/`return`), Association with roles/multiplicities, Composition (`DispatchController *- BatteryPhysics`), Generalization (`GRUAutoencoder`, `GNNAutoencoder |> SequenceDetector`, alongside siblings `LSTMAutoencoder`, `VAEModel`, `DDPMDetector`), Dependency (`-->`), and Stereotyped Enumerations (`AttackFamily`, `DispatchAction`).

![UML Class and Package Diagram](diagrams/uml_class_package.png)

---

## 4. Behavioral Interaction Modeling: Sequence & Collaboration (*Slide Set 9, pp. 2–9*)

Both diagrams enforce **identical hierarchical stimulus numbering (`1..9`)** across object lifelines and structural links:
- **Sequence Diagram `(a)`:** Emphasizes chronological time ordering, object activation bars, synchronous calls (`solid filled triangle`), and dashed return arrows (`3`, `7`, `9`).
- **Collaboration Diagram `(b)`:** Emphasizes structural links connecting `:Operator`, `:XGBDefense`, `:GRUAEEnsemble`, `:DispatchCtrl`, and `:BESSPlant`.

![UML Sequence and Collaboration Diagrams](diagrams/uml_sequence_collab.png)

---

## 5. Behavioral Finite-State Lifecycle: State Chart Diagram (*Slide Set 9, pp. 11–13*)

Models the hour-by-hour state transitions of incoming telemetry and battery operating states using **initial state** (filled circle), **final settlement state** (bullseye circle), **rounded states**, and explicit **`trigger [guard] / activity`** labels:

![UML State Chart Diagram](diagrams/uml_statechart.png)

---

## 6. Physical Architecture: Component (UML 2 Interfaces) & Deployment (*Slide Set 9, pp. 14–19*)

- **Component Diagram `(a)`:** Captures code module organization across `src/`, `scripts/`, `tests/`, `data_cache/`, and `artifacts_v3/`, featuring **UML 2 provided lollipop interfaces (`O—`: `ICausalSeries`, `ISanitizedFeed`)** paired with **required socket interfaces (`)—`)** and dashed dependency arrows (`<<orchestrates>>`, `<<reads>>`, `<<writes>>`).
- **Deployment Diagram `(b)`:** Maps software execution components onto physical hardware nodes: external `<<server>> CAISO OASIS Portal`, `<<network>> HTTPS / TLS 1.3 & Local IPC Bus`, `<<processor>> Compute Host (i7-1355U, 16 GB RAM)` running Python 3.14 / PyTorch 2.4 / XGBoost 2.0 / SciPy HiGHS, and `<<device>> BESS SCADA / Inverter PLC (10 MW / 10 MWh, eta_rt = 80%)`.

![UML Component and Deployment Diagrams](diagrams/uml_component_deployment.png)
