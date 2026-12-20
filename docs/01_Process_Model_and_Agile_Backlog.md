# 01. Software Process Model, Engineering Rationale & Agile Backlog

> **Course Alignment:** UCS503 Software Engineering (`Slide Sets 1, 2, 3, 13`, `Agile Requirements - User Stories`) & PSC292 Engineering Design Project  
> **Project:** *Anomaly-Aware Battery Energy Arbitrage Using Recurrent Autoencoders and Q-Learning*  

---

## 1. Software Engineering Justification & Domain Classification

### 1.1 Evolution from Exploratory Prototype to Engineered Product
As emphasized in *Slide Set 1 & 2 (Introduction to Software Engineering)*, a small script can be written informally for ad-hoc experimentation, whereas a multi-stage cyber-physical decision system must apply disciplined software engineering principles to avoid complexity explosion, silent lookahead leaks, and unmaintainable monolithic code. This project explicitly evolved across three engineering generations visible in the repository:
1. **Exploratory Notebook Phase (`archives/`):** Monolithic Jupyter prototypes combining CAISO downloads, neural training, and optimization in shared global state (introducing subtle temporal leakage and non-reproducible state).
2. **Modular Causal Library (`src/` + `tests/`):** Decomposed the core algorithms into 9 cohesive Python modules (`1,024 LOC` / `764 SLOC`) with strict causality rules, unit-tested physical bounds (`tests/test_pipeline.py`), and explicit split masks (`Training`, `Validation`, `Primary Test Window`).
3. **Unified Reproducible Benchmark (`scripts/run_unified_benchmark.py` + `regenerate_unified_figures.py`):** Engineered end-to-end orchestration (`2,577 LOC` / `2,161 SLOC` across active scripts) backing the IEEE manuscript (`paper/FINAL.tex`) and structured JSON artifacts (`artifacts_v3/`).

### 1.2 Software Application Domain Classification (*Slide Set 2, pp. 19–26*)
| Category | Mapping in This Project |
|---|---|
| **Engineering & Scientific Software** | Discrete-time battery physics equations, Pyomo/HiGHS linear programming (`24-hour Rolling LP`), four-product reserve co-optimization, and analytical break-even precision $p^*$. |
| **Artificial Intelligence Software** | Unsupervised sequence reconstruction (`GRU-AE`, `LSTM-AE`, `VAE`, `DDPM`, `GNN-AE`, `MV-LSTM`), Isolation Forest, calibrated `XGBoost` telemetry screening, `DQN`, and tabular Q-learning (`250` states). |
| **Real-Time Analytical Constraints** | Strict causal window constraint ($t$-only observation horizon) achieving `0.055 ms/h` feature extraction and `4.96 ms` per 24-h GRU-AE block (`24.8 ms` 5-seed ensemble, $<0.0083\%$ of a 5-min CAISO RTD interval). |

### 1.3 Essential Software Quality Attributes (*Slide Set 2, p. 7*)
- **Maintainability:** Separation of concerns between `src/` primitives, `scripts/` experiment orchestration, `artifacts_v3/` outputs, and `tests/` invariant checks.
- **Dependability & Integrity:** Zero-lookahead causality enforcement, physical converter power/SoC clipping (`[0, 10] MW / [0, 10] MWh`), and precision-calibrated telemetry sanitization (`0.0%` clean overhead).
- **Efficiency:** Sub-25 ms inference latency and closed-form hourly reserve allocation for tabular Q-learning.
- **Reproducibility & Usability:** CLI flags (`--stage clean|adv|all`), seeded RNG determinism (`SEEDS = [0..4]`), and automated 600-DPI IEEE plot generation.

---

## 2. Process Framework & Methodology Selection

### 2.1 Generic Process Framework & Umbrella Activities (*Slide Set 3, pp. 4–6*)
1. **Communication:** Stakeholder alignment with grid-analytics domain goals, CAISO OASIS settlement mechanics, and IEEE reviewer expectations.
2. **Planning:** Function Point estimation, WBS across telemetry ingestion, detector benchmarking, RL control, and adversarial evaluation, plus compute budgeting.
3. **Modeling:** Requirements engineering (SRS), structured flow modeling (DFDs/PSPEC), and object/behavioral modeling (UML Use Case, Class, Sequence, State, Component, Deployment diagrams).
4. **Construction:** Modular Python/PyTorch/XGBoost/SciPy implementation coupled with white-box and physics-invariant automated testing (`tests/test_pipeline.py`).
5. **Deployment & Verification:** Reproducible benchmark execution (`artifacts_v3/`), manuscript figure regeneration (`figs/`, `paper/`), and final V-model acceptance audit.

**Umbrella Activities Applied:** Software Configuration Management (Git history + pinned dependencies in `requirements.txt`), Software Quality Assurance (`compileall`, `10/10` unit tests, zero-overfull LaTeX checks), Risk Management (mitigating lookahead leakage and overfitting to single attack families), and Measurement (LOC, FP, latency, statistical $p$-values).

### 2.2 Comparative Evaluation & Justified Process Model (*Slide Set 3, pp. 13–22*)
| Process Model | Strengths | Limitations for This Project | Verdict |
|---|---|---|---|
| **Classical Waterfall** | Clear sequential milestones and documentation sign-off | Cannot accommodate iterative ML hyperparameter discovery, causal leak refactoring, or emerging adversarial threat findings | Rejected |
| **Prototyping Model** | Fast exploration of CAISO data and RL convergence | Pure prototyping lacks test discipline and produced legacy notebook debt (`archives/`) | Partial (used only in initial feasibility exploration) |
| **V-Model** | Strong explicit mapping between design levels and test verification levels | Rigid upfront requirements block iterative tuning of anomaly detectors and Q-state discretizations | Adopted for **Verification Spine** |
| **Agile (Scrum)** | Rapid 2-week incremental increments, backlog reprioritization based on empirical AUROC/profit telemetry | Light formal documentation unless paired with engineering artifacts | Adopted for **Delivery Cadence** |

**Selected Model — Hybrid Iterative-Incremental (Scrum) with V-Model Verification:**  
Because the system blends well-defined physical battery/market invariants (ideal for V-Model contract verification) with empirical ML/RL discovery (where causal ablation results reshape downstream features and state tuples), combining **Scrum Sprints** for incremental construction with a strict **V-Model Test Gate** (`tests/test_pipeline.py`) per increment delivers both agility and scientific rigor.

---

## 3. Scrum Governance: Roles, Ceremonies & Artifacts (*Slide Set 13, pp. 12–17*)

### 3.1 Scrum Roles
- **Product Owner (`Domain Lead / Faculty Advisor`):** Defines acceptance criteria for CAISO market realism, IEEE publishability, economic interpretability, and defense break-even metrics.
- **Scrum Master / Engineering Lead (`Core Maintainer`):** Enforces causality hygiene, manages sprint scope, removes CAISO API/data-gap blockers, and enforces V-Model regression gates.
- **Development & Research Team (`Contributors`):** Designs and verifies `src/` modules, neural autoencoders, Q-learning/Rolling LP controllers, and visualization scripts.

### 3.2 Scrum Ceremonies & Cadence
- **Sprint Planning:** Selects prioritized User Stories from the Product Backlog into the Sprint Backlog based on dependency order (Data -> Causality -> Detectors -> Dispatch -> Adversarial Defense).
- **Daily Sync / Progress Review:** Short progress & blocker triage around causality checks, seed variance, and solver runtime.
- **Sprint Review:** Demonstrates executable sprint increments (e.g., passing invariant tests, updated JSON metrics in `artifacts_v3/`, regenerated 600-DPI figures).
- **Sprint Retrospective:** Identifies engineering improvements (e.g., isolating legacy scripts into `archives/legacy_scripts/`, adding automated lookahead leakage tests).

---

## 4. Product & Sprint Backlog (5 Sprints)

| ID | Sprint | Backlog Item | Linked Req. | Status |
|---|---|---|---|---|
| `PB-01` | Sprint 1 | CAISO OASIS LMP + 4-AS ingestor, UTC->PT alignment & gap audit (`27,840 h`) | `FR-01, FR-02` | Done |
| `PB-02` | Sprint 1 | Disjoint temporal partitions (`Training`, `Validation`, `Primary Test Window`) | `FR-03, NFR-06` | Done |
| `PB-03` | Sprint 2 | Strictly causal 17-feature pipeline & causal expected price fallback | `FR-04, NFR-06` | Done |
| `PB-04` | Sprint 2 | 10-case causality & physics invariant unit test suite (`tests/test_pipeline.py`) | `DR-02, NFR-07` | Done |
| `PB-05` | Sprint 3 | 7-detector benchmark suite (`GRU-AE`, `LSTM-AE`, `VAE`, `DDPM`, `iForest`, `MV-LSTM`, `GNN-AE`) | `FR-05, FR-06` | Done |
| `PB-06` | Sprint 3 | Discrete `250`-state Tabular Q-Learning, DQN, Quantile Heuristic & `24-h Rolling LP` | `FR-07, FR-08, FR-09` | Done |
| `PB-07` | Sprint 4 | Closed-form 4-product CAISO AS reserve co-optimization (`RegUp`, `RegDown`, `Spin`, `NonSpin`) | `FR-10, DR-01` | Done |
| `PB-08` | Sprint 4 | Adversarial spoofing injectors (`Naive`, `Adaptive`, `Sinusoidal`) & calibrated XGBoost sanitizer | `FR-11, FR-12, NFR-01` | Done |
| `PB-09` | Sprint 5 | Analytical break-even precision ($p^*$) ablation & 12-pair cross-attack transfer matrix | `FR-13, FR-14, DR-05` | Done |
| `PB-10` | Sprint 5 | Reproducible 600-DPI IEEE figure script, manuscript sync & SE course documentation | `FR-15, FR-16, NFR-09` | Done |

---

## 5. Agile Requirements: INVEST User Stories (*User Stories & Cards*)

Each story below adheres to the **3-Part User Story Card** structure (`Card` — Who/What/Why; `Conversation` — design refinements; `Confirmation` — verifiable acceptance tests) and the **INVEST** criteria (**I**ndependent, **N**egotiable, **V**aluable, **E**stimable, **S**mall, **T**estable).

### `US-01`: Strictly Causal Market Feature Extraction
- **Front (Card):** *As a grid dispatch researcher, I want all telemetry features at hour $t$ computed exclusively from prices at $\le t$ so that offline backtests accurately reflect causal online operation.*
- **Priority / Effort:** High / 5 Story Points
- **Conversation (Design Notes):** Early notebooks used centered rolling windows (`center=True`) and `shift(-window)`, leaking future price reversals into $t$. Replaced with `f_robust_z`, trailing medians, backward differences, and causal 168-h ranks in `src/features.py` (`FEATURE_COLS`).
- **Back (Confirmation / Acceptance Criteria):**
  1. Perturbing prices at any hour $\tau > t$ produces `0.0` numerical change in `build_causal_features` and `expected_price_causal` for all hours $\le t$ (`test_features_are_strictly_causal`).
  2. Pipeline tolerates missing gaps, constant segments, and zero variance without generating `NaN`/`Inf` (`test_feature_pipeline_resilience_to_edge_cases`).
  3. Average extraction latency stays $< 0.2\text{ ms/h}$ (`0.055 ms/h` achieved).

### `US-02`: Causal 24-Hour Market Pattern Scoring via GRU-AE Ensemble
- **Front (Card):** *As an algorithmic trader, I want anomalous 24-hour market blocks scored by a 5-seed recurrent autoencoder ranked causally against training quantiles so that rare scarcity regimes are separated from routine solar cycles.*
- **Priority / Effort:** High / 8 Story Points
- **Conversation (Design Notes):** Evaluated `GRU-AE` (`latent=4`, `hidden=32`, weight decay $10^{-3}$), `LSTM-AE`, `VAE`, `DDPM`, `iForest`, `MV-LSTM`, and `GNN-AE` across non-overlapping midnight-aligned 24-h DAM blocks (`causal_rank` against training observations only).
- **Back (Confirmation / Acceptance Criteria):**
  1. `TrainStats` normalization uses training data only; changing validation/test values leaves scaled training outputs invariant (`test_train_stats_use_only_training_data`).
  2. GRU-AE 5-seed ensemble attains AUROC $\ge 0.95$ against proxy labels on the `6,216 h` Primary Test Window (`0.978` achieved; `100.0%` precision at `0.5%` / `32` alerts).

### `US-03`: Anomaly-Conditioned Tabular Q-Learning Dispatch
- **Front (Card):** *As a BESS asset operator, I want discrete Q-learning conditioned on GRU-AE pattern scores so that battery stored energy is preserved for legitimate price spikes instead of chattering on noise.*
- **Priority / Effort:** High / 8 Story Points
- **Conversation (Design Notes):** `250`-state table $s = (p_z \in \{0..9\}, a_{\text{flag}} \in \{0..4\}, s_{\text{soc}} \in \{0..4\})$ with fixed $\alpha=0.15, \gamma=0.95$ enforces Bellman contraction while eliminating shared-weight DQN gradient instability under heavy tails.
- **Back (Confirmation / Acceptance Criteria):**
  1. Across 5 seeds (`0..4`), Q+GRU-AE increases mean energy-only test profit significantly ($p < 0.05$) over unconditioned Q-learning (`+75.1%`: `$6,930` -> `$12,135`, $p=0.0108$).
  2. Cross-seed standard deviation drops by $>50\%$ (`-83.0%`: `$2,645` -> `$450`, $p=0.0046$) and EFCs drop by $>20\%$ (`-24.0%`: `118.1` -> `89.7`).

### `US-04`: Physical Feasible-Power Clipping & Conservation Invariants
- **Front (Card):** *As a power systems engineer, I want every dispatch action clipped to converter power limits and battery energy bounds so that no infeasible schedule is ever executed or credited.*
- **Priority / Effort:** Critical / 5 Story Points
- **Conversation (Design Notes):** Enforced inside both `simulate_step_clip` and `rolling_dispatch` (`P_max = 10 MW`, `C = 10 MWh`, $\eta = \sqrt{0.80}$ in unified benchmark / `0.90` in `src/config.py`).
- **Back (Confirmation / Acceptance Criteria):**
  1. Stored energy stays strictly within $[0, C]$ across random/extreme charge/discharge sequences (`test_dispatch_respects_battery_physics`).
  2. Maximum single-hour deliverable power respects $P_{\text{dis}} \le \min(P_{\max}, \eta E_t / \Delta t)$ (`test_battery_feasible_power_limits_under_efficiency`).

### `US-05`: Four-Product Ancillary Reserve Co-Optimization
- **Front (Card):** *As a revenue optimization manager, I want residual upward and downward power/energy headroom allocated across CAISO Regulation Up, Regulation Down, Spinning, and Non-Spinning reserves so that idle/partial intervals earn full capacity value.*
- **Priority / Effort:** High / 5 Story Points
- **Conversation (Design Notes):** Uses closed-form hourly linear allocation for Q-learning and heuristic trajectories, alongside joint linear co-optimization in `Rolling LP`.
- **Back (Confirmation / Acceptance Criteria):**
  1. Upward reserves satisfy $P_t^{\text{dis}} + C_t^{\text{ru}} + C_t^{\text{sp}} + C_t^{\text{nsp}} \le P_{\max}$ and energy duration bounds $\eta_{\text{dis}} E_t \ge (P_t^{\text{dis}} + C_t^{\text{ru}} + C_t^{\text{sp}})\Delta t$.
  2. Co-optimized Q+GRU-AE outperforms co-optimized heuristic revenue (`$322,137` vs. `$275,280`, `+17.0%`) with lower cycle wear.

### `US-06`: Calibrated XGBoost Telemetry Screening & Price Sanitization
- **Front (Card):** *As a grid cybersecurity engineer, I want spoofed SP15 price spikes screened by a precision-calibrated XGBoost defense prior to dispatch so that attacks are mitigated without hurting clean-market profits.*
- **Priority / Effort:** High / 8 Story Points
- **Conversation (Design Notes):** Combines Stage-1 auxiliary scores (`VAE`, `iForest`, `LOF`) with causal features; uses `conservative_threshold(..., target_precision=0.99)` selected exclusively on Validation. Flagged prices replace raw telemetry via `defend_by_price_correction`.
- **Back (Confirmation / Acceptance Criteria):**
  1. Unflagged clean hours produce identical dispatch value to raw clean telemetry (`0.0%` clean overhead; `test_attack_leaves_settlement_and_unflagged_hours_untouched`).
  2. Under Sinusoidal spoofing, defense recovers $>50\%$ of Rolling LP (`+56.3%`) and $>70\%$ of Q+GRU-AE (`+79.6%`) losses.

### `US-07`: Analytical Break-Even Precision & Cross-Attack Transfer Diagnostic
- **Front (Card):** *As a risk analyst, I want empirical $/TP, $/FP, break-even precision $p^*$, and cross-attack transfer matrices computed per controller so that we know precisely when an imperfect detector creates or destroys economic value.*
- **Priority / Effort:** Medium / 5 Story Points
- **Conversation (Design Notes):** Compares XGBoost (`$19.58/h` saved/TP, `-$16.41/h` lost/FP, $\bar{p}^*=0.513 < p=0.837$) vs. naive robust-$z$ thresholding (`-$271.62/h`/FP, $\bar{p}^*=0.952 > p=0.790$) and evaluates 12 `(source -> target)` pairs across `Naive`, `Adaptive`, `Sinusoidal`.
- **Back (Confirmation / Acceptance Criteria):**
  1. Defense value equals `0` at break-even check when TP and FP impacts balance (`test_breakeven_precision_neutrality`).
  2. Constrained causal defense cannot exceed unattacked clairvoyant optimum (`test_constrained_defence_cannot_beat_the_unattacked_optimum`).
  3. Transfer matrix logs all `12` source-target combinations across `5` seeds in `artifacts_v3/adv_results.json`.

### `US-08`: Reproducible 600-DPI IEEE Figure & Verification Pipeline
- **Front (Card):** *As a publication author, I want every figure and summary check generated directly from JSON experiment outputs via one script so that zero manual plot edits or hardcoded numbers exist.*
- **Priority / Effort:** Medium / 3 Story Points
- **Conversation (Design Notes):** `scripts/regenerate_unified_figures.py` reads `artifacts_v3/*.json` and outputs all 7 600-DPI PNGs to both `figs/` and `paper/`.
- **Back (Confirmation / Acceptance Criteria):**
  1. Executing `python scripts/regenerate_unified_figures.py` finishes with exit code `0` and updates all 7 figures in both directories.
  2. `python -m compileall -f -q src scripts tests params.py` returns `0` warnings and `python tests/test_pipeline.py` reports `10/10 passed`.
