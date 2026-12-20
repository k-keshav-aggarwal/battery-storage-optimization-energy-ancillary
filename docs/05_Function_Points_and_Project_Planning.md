# 05. Function Point Analysis, Size Metrics & Project Planning

> **Course Alignment:** UCS503 Software Engineering (`Slide Set 16: Project Planning and Function Points` & `Slide Set 3: Management Umbrella Activities`)

---

## 1. Albrecht Function Point Analysis (FPA)

Function Point Analysis quantifies functional size independently of programming language by decomposing the system into **Data Function Types** (`ILF`, `EIF`) and **Transactional Function Types** (`EI`, `EO`, `EQ`) using Table 1 & Table 2 weighting factors (*Slide Set 16, pp. 3–13*).

### 1.1 System Boundary & Grounded Functional Unit Inventory

#### A. External Inputs (`EI`: `3` Low, `4` Avg, `3` High -> Total `10` EIs)
| ID | Elementary Process | Complexity | Source Module |
|---|---|---|---|
| `EI-01` | CLI benchmark configuration (`--stage`, `--seeds`, `--attack`, `--flag-budget`) | Low (3) | `scripts/run_unified_benchmark.py`, `run_experiment.py` |
| `EI-02` | OASIS refresh trigger & date window (`--refresh --start --end`) | Low (3) | `scripts/pull_prices.py` |
| `EI-03` | Physical plant specification ingest (`10 MW / 10 MWh`, `eta`, `c_fee`, `c_deg`, `E0`) | Low (3) | `params.py`, `src/config.py`, `run_unified_benchmark.py` |
| `EI-04` | Chronological dataset partitioner (`tr_mask`, `va_mask`, `te_mask`) | Average (4) | `src/data.py:split_masks` |
| `EI-05` | Synthetic FDI injection engine (`Naive`, `Adaptive`, `Sinusoidal`, `seed`) | Average (4) | `src/attack.py:ATTACKS` |
| `EI-06` | `17`-feature causal stream builder & fallback estimator | Average (4) | `src/features.py:build_causal_features` |
| `EI-07` | XGBoost classifier fit & validation threshold calibrator (`F1` & `99%` precision) | Average (4) | `src/classify.py:train_classifier`, `conservative_threshold` |
| `EI-08` | Unsupervised 24-h block autoencoder ensemble training (`GRU-AE`, `LSTM-AE`, `VAE`, `DDPM`) | High (6) | `run_unified_benchmark.py`, `src/detect.py` |
| `EI-09` | Multi-hub spatial Graph Attention autoencoder training (`NP15`, `SP15`, `ZP26`) | High (6) | `run_unified_benchmark.py:GNNAutoencoder` |
| `EI-10` | Discrete 250-state tabular Q-learning & DQN policy update loop | High (6) | `run_unified_benchmark.py:train_tabular_q` |

#### B. External Outputs (`EO`: `2` Low, `4` Avg, `5` High -> Total `11` EOs)
| ID | Output / Artifact | Complexity | Source Module |
|---|---|---|---|
| `EO-01` | Console experiment status & CLI help/error summaries | Low (4) | `scripts/run_experiment.py`, `run_breakeven.py` |
| `EO-02` | Automated `test_pipeline.py` PASS/FAIL assertion report (`10` checks) | Low (4) | `tests/test_pipeline.py` |
| `EO-03` | Clean arbitrage & cycling report (`Profit`, `EFCs`, `bootstrap_ci`, Welch $t$, $F$-test) | Average (5) | `src/evaluate.py`, `artifacts_v3/clean_results.json` |
| `EO-04` | Four-product ancillary reserve schedule (`RegUp`, `RegDown`, `Spin`, `NonSpin`) | Average (5) | `run_unified_benchmark.py:allocate_hourly_reserves_exact` |
| `EO-05` | Break-even precision ($p^*$, `$/TP`, `$/FP`) & additivity residual output | Average (5) | `scripts/run_breakeven.py`, `adv_results.json` |
| `EO-06` | System architecture & SoC/price timeline PNG figures (`600 DPI`) | Average (5) | `scripts/regenerate_unified_figures.py` |
| `EO-07` | Full `adv_results.json` dual-controller adversarial recovery table | High (7) | `run_unified_benchmark.py` (`--stage adv`) |
| `EO-08` | `12`-pair cross-attack transfer matrix (`results_transfer.json` & heatmap) | High (7) | `scripts/run_transfer.py`, `regenerate_unified_figures.py` |
| `EO-09` | Multi-model ROC & low-FPR inset plots across 7 detector ensembles | High (7) | `scripts/regenerate_unified_figures.py:roc_curves.png` |
| `EO-10` | Aligned energy profit + spread PnL + trade count multi-panel figure | High (7) | `scripts/regenerate_unified_figures.py:profit_comparison.png` |
| `EO-11` | Realized physical BESS SCADA setpoints & sanitized hourly dispatch trace | High (7) | `src/dispatch.py:rolling_dispatch`, `simulate_step_clip` |

#### C. External Inquiries (`EQ`: `2` Low, `3` Avg, `1` High -> Total `6` EQs)
| ID | Query Process | Complexity | Source Module |
|---|---|---|---|
| `EQ-01` | Read local compressed CAISO cache metadata & coverage bounds | Low (3) | `src/data.py:load_hourly` |
| `EQ-02` | Lookup validation flag-budget cutoff (`select_detector_threshold`) | Low (3) | `src/classify.py`, `run_unified_benchmark.py` |
| `EQ-03` | Query causal trailing expectation fallback price (`expected_price_causal`) | Average (4) | `src/features.py` |
| `EQ-04` | Query empirical training CDF rank (`causal_rank`) | Average (4) | `run_unified_benchmark.py` |
| `EQ-05` | Query discrete $Q(s, a)$ greedy optimal action for $(p_z, a_{\text{flag}}, s_{\text{soc}})$ | Average (4) | `run_unified_benchmark.py` |
| `EQ-06` | Query `artifacts_v3/` structured metrics for dynamic figure & table rendering | High (6) | `scripts/regenerate_unified_figures.py` |

#### D. Internal Logical Files (`ILF`: `1` Low, `3` Avg, `2` High -> Total `6` ILFs)
| ID | Data Store / Entity | Complexity | Physical Backing |
|---|---|---|---|
| `ILF-01` | System parameters & split boundaries registry | Low (7) | `src/config.py`, `params.py` |
| `ILF-02` | Partitioned hourly CAISO price & split-mask frame (`27,840 h`) | Average (10) | `data_cache/merged_df_clean.csv.gz` |
| `ILF-03` | Calibrated `XGBClassifier` + validation operating thresholds | Average (10) | `ClassifierResult` (`src/classify.py`) |
| `ILF-04` | `250 x 3` Tabular Q-value matrix & BESS SoC state trace | Average (10) | `train_tabular_q` state buffer |
| `ILF-05` | 5-seed detector bundle weights, reconstruction MSEs & `TrainStats` | High (15) | `DetectorBundle`, `GRUAutoencoder` |
| `ILF-06` | Reproducibility benchmark artifacts JSON store (`clean` & `adv`) | High (15) | `artifacts_v3/clean_results.json`, `adv_results.json` |

#### E. External Interface Files (`EIF`: `1` Low, `2` Avg, `1` High -> Total `4` EIFs)
| ID | External Data File / Interface | Complexity | Physical Source |
|---|---|---|---|
| `EIF-01` | Local archived CAISO AS pickle store | Low (5) | `cache_as_20230101_20251231.pkl` |
| `EIF-02` | CAISO OASIS DAM Hourly LMP ZIP/CSV external schema (`PRC_LMP`) | Average (7) | `oasis.caiso.com` (`scripts/pull_prices.py`) |
| `EIF-03` | CAISO OASIS 4-Product Ancillary Services schema (`PRC_AS`) | Average (7) | `oasis.caiso.com` (`gridstatus` / `PRC_AS`) |
| `EIF-04` | External HiGHS / PyTorch / XGBoost binary solver interfaces | High (10) | `scipy.optimize.linprog`, `torch.nn`, `xgboost` |

---

### 1.2 Table 2: Unadjusted Function Point (`UFP`) Calculation (*Slide Set 16, p. 10 & 12*)

$$\text{UFP} = \sum_{i=1}^{5} \sum_{j=1}^{3} Z_{ij} w_{ij}$$

| Functional Unit Type | Low Count $\times$ Weight | Average Count $\times$ Weight | High Count $\times$ Weight | Subtotal |
|---|---|---|---|---|
| **External Inputs (EI)** | $3 \times 3 = 9$ | $4 \times 4 = 16$ | $3 \times 6 = 18$ | **43** |
| **External Outputs (EO)** | $2 \times 4 = 8$ | $4 \times 5 = 20$ | $5 \times 7 = 35$ | **63** |
| **External Inquiries (EQ)** | $2 \times 3 = 6$ | $3 \times 4 = 12$ | $1 \times 6 = 6$ | **24** |
| **Internal Logical Files (ILF)** | $1 \times 7 = 7$ | $3 \times 10 = 30$ | $2 \times 15 = 30$ | **67** |
| **External Interface Files (EIF)** | $1 \times 5 = 5$ | $2 \times 7 = 14$ | $1 \times 10 = 10$ | **29** |
| **Total Unadjusted Function Points (UFP)** | | | | **226** |

---

### 1.3 General System Characteristics ($F_1$–$F_{14}$) & Complexity Adjustment Factor (`CAF`) (*Slide Set 16, pp. 13–14*)

Scale: `0 = No Influence`, `1 = Incidental`, `2 = Moderate`, `3 = Average`, `4 = Significant`, `5 = Essential`.

| # | GSC Question (*Table 3 Verbatim*) | Rating ($F_i$) | System Justification |
|---|---|---|---|
| $F_1$ | Reliable backup and recovery required? | **4** | Persistent compressed data caches, OASIS retry checkpoints, deterministic seeds `0..4`. |
| $F_2$ | Data communication required? | **3** | Live HTTPS CAISO OASIS ZIP downloads + chunked market polling. |
| $F_3$ | Distributed processing functions? | **2** | Independent 5-seed training workers & modular stage selection. |
| $F_4$ | Performance critical? | **5** | Strict real-time envelope (`4.96 ms` per 24-h GRU-AE block inside 5-min RTD intervals). |
| $F_5$ | Heavily utilized operational environment? | **3** | Runs efficiently alongside HiGHS LP & PyTorch on 16 GB CPU workstations. |
| $F_6$ | On-line data entry required? | **2** | CLI runtime options (`--stage`, `--attack`, `--pairs`). |
| $F_7$ | On-line entry over multiple screens/operations? | **1** | Single command-line pipeline invocation per stage. |
| $F_8$ | Master files updated on-line? | **3** | Updates canonical caches (`merged_df_clean.csv.gz`) and `artifacts_v3/*.json`. |
| $F_9$ | Inputs, outputs, files, or inquiries complex? | **4** | Multi-hub LMPs, 4 AS reserve prices, 12-pair heatmaps, 600-DPI dual-axis charts. |
| $F_{10}$ | Internal processing complex? | **5** | Recurrent/GAT autoencoders, causal quantile CDF ranking, calibrated XGBoost, Q-learning, HiGHS LP co-optimization, and analytical $p^*$ ablation. |
| $F_{11}$ | Code designed to be reusable? | **4** | Decoupled `src/` package shared cleanly across v2/v3 scripts and unit tests. |
| $F_{12}$ | Conversion and installation included in design? | **3** | UTC->Pacific Time localization, gap handling, `requirements.txt` environment setup. |
| $F_{13}$ | Multiple installations in different organizations? | **3** | Portable open-source academic repository across Linux/macOS/Windows environments. |
| $F_{14}$ | Application designed to facilitate change & ease of use? | **4** | Decoupled physical constants and data-driven plot scripts (`0` hardcoded metrics). |
| | **Total Degree of Influence ($\sum F_i$)** | **46** | |

$$\text{CAF} = 0.65 + 0.01 \sum_{i=1}^{14} F_i = 0.65 + 0.01(46) = \mathbf{1.11}$$

$$\text{Adjusted Function Points (FP)} = \text{UFP} \times \text{CAF} = 226 \times 1.11 = \mathbf{250.86 \approx 251\text{ FP}}$$

---

## 2. Measured Codebase Size, COCOMO Effort & Quality Metrics (*Slide Set 16, p. 15*)

### 2.1 Measured Repository Code Size (Verified Direct File Count)
| Package / Scope | Total LOC | Non-Blank Non-Comment SLOC | Modules / Classes |
|---|---|---|---|
| `src/` (Core Causal Modules) | 1,024 | 764 | 9 files, 4 data/model classes, 33 functions |
| `scripts/` (Canonical Benchmark, Figures, Fetcher) | 2,577 | 2,161 | 6 files, 6 PyTorch model classes, 49 functions |
| `tests/` (`test_pipeline.py`) | 194 | 142 | 1 file, 10 invariant tests + runner |
| Root Config (`params.py`) | 50 | 30 | 1 file |
| **Total Active Python Engineering Codebase** | **3,845** | **3,097** | **17 files, 10 classes, 93 functions** |

*(Excluding `scripts/generate_course_diagrams.py` added solely to render docsdiagrams, and excluding `archives/` historical prototypes.)*

### 2.2 COCOMO Effort & Schedule Benchmarks
For **3.097 KSLOC**:
- **Basic Organic Mode** ($E = 2.4(\text{KSLOC})^{1.05},\; D = 2.5 E^{0.38}$):  
  Effort $E = \mathbf{7.87\text{ Person-Months}}$, Duration $D = \mathbf{5.47\text{ Months}}$
- **Basic Semi-Detached Mode** ($E = 3.0(\text{KSLOC})^{1.12},\; D = 2.5 E^{0.35}$ — best fit for ML + mathematical optimization R&D):  
  Effort $E = \mathbf{10.64\text{ Person-Months}}$, Duration $D = \mathbf{5.72\text{ Months}}$

### 2.3 Software Project Metrics (*Slide Set 16, p. 15 Formulae*)
- **Language Expansion Ratio (Gearing Factor):** $3,097 / 250.86 = \mathbf{12.35\text{ Python SLOC / FP}}$ ($15.33\text{ total LOC / FP}$ — confirming Python's expressive leverage vs. ~50–100 SLOC/FP in C/Java).
- **Productivity (Semi-Detached baseline):** $250.86 / 10.64 = \mathbf{23.58\text{ FP / Person-Month}}$.
- **Defect Removal & Quality:** `1` broken script import fixed during final audit (`pull_prices.py`) + `4` obsolete prototype files isolated into `archives/legacy_scripts/`, leaving `0` syntax warnings and `10/10` unit tests passing (**Defect Density = $0.004\text{ residual defects / FP}$** post-verification).
- **Documentation Metric:** Across `10`-page IEEE paper (`FINAL.pdf`) + ~`35` pages of SE specs/UML/DFD manuals (`~45 pages` total) -> **$\approx 0.179\text{ Pages / FP}$**.

---

## 3. Work Breakdown Structure (`WBS`) & PERT/CPM Schedule

| Act. | Task Name | Predecessor | $t_o$ (w) | $t_m$ (w) | $t_p$ (w) | Expected $t_e = \frac{t_o + 4t_m + t_p}{6}$ | Variance $\sigma^2 = \left(\frac{t_p-t_o}{6}\right)^2$ |
|---|---|---|---|---|---|---|---|
| **A** | Problem Inception & Literature Review | -- | 0.5 | 1.0 | 1.5 | **1.000 w** | 0.0278 |
| **B** | CAISO OASIS Ingestion & Cleaning | A | 1.0 | 1.5 | 2.5 | **1.583 w** | 0.0625 |
| **C** | SRS, QFD, DFD & UML Modeling | A | 1.0 | 1.5 | 2.0 | **1.500 w** | 0.0278 |
| **D** | `17` Causal Features & Physics Tests | B | 1.0 | 1.5 | 2.5 | **1.583 w** | 0.0625 |
| **E** | `7`-Detector Autoencoder Suite | D | 1.5 | 2.0 | 3.0 | **2.083 w** | 0.0625 |
| **F** | Q-Learning, Rolling LP & 4-AS Reserves | E | 1.5 | 2.0 | 3.0 | **2.083 w** | 0.0625 |
| **G** | XGBoost Defense & Break-Even $p^*$ | F | 1.0 | 1.5 | 2.5 | **1.583 w** | 0.0625 |
| **H** | Transfer Matrix & Unified Benchmark | C, G | 1.0 | 1.5 | 2.0 | **1.500 w** | 0.0278 |
| **I** | 600-DPI Figs, IEEE Paper & V&V Sign-off | H | 1.0 | 1.5 | 2.0 | **1.500 w** | 0.0278 |

- **Critical Path:** `A -> B -> D -> E -> F -> G -> H -> I`
- **Expected Critical Path Duration:** $\sum t_e = \mathbf{12.92\text{ weeks}}$ ($\approx 1\text{ academic semester}$), Standard Deviation $\sigma_{\text{CP}} = \sqrt{\sum \sigma^2} = \mathbf{0.63\text{ weeks}}$.
- **Non-Critical Path Slack:** Activity `C` (`SRS & Design Modeling`, early start week `1.0`, latest finish week `9.92`) holds **8.42 weeks** of total float relative to Task `H`, allowing iterative model refinement in Scrum sprints without delaying integration.

---

## 4. Software Risk Register (*Slide Set 3 Umbrella Activities*)

| Risk ID | Risk Description | Likelihood | Impact | Mitigation Implemented in Codebase |
|---|---|---|---|---|
| **R-01** | Future lookahead leakage via centered windows or global scalers | High | Critical | Stripped legacy centered features; added unit assertions `test_features_are_strictly_causal` & `test_train_stats_use_only_training_data`. |
| **R-02** | High false-positive cost on legitimate scarcity spikes (`-$271.62/h`) | High | High | Replaced `|z|>k` rule with `conservative_threshold(..., target_precision=0.99)` and quantified analytical break-even $\bar{p}^*=0.513$. |
| **R-03** | DQN Q-value explosion under heavy-tailed SP15 price excursions | Medium | High | Adopted discrete `250`-state Tabular Q-learning guaranteeing strict $\gamma$-contraction (`+75.1%` profit, `-83.0%` SD). |
| **R-04** | Negative cross-attack transfer on unseen adaptive ramps | High | Medium | Explicitly diagnosed (`-25.9%` LP recovery), reported in Table VI & Fig. 7, and flagged out-of-distribution defense calibration as future work. |
| **R-05** | CAISO OASIS downtime / post-Mar. 2026 4,464-h outage | Medium | Medium | Audited gap explicitly, truncated Primary Test Window cleanly at `2026-03-16 23:00 PT`, and bundled compressed offline cache. |
