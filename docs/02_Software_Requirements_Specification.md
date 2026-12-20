# 02. Software Requirements Specification (SRS) & Traceability Matrix

> **Course Alignment:** UCS503 Software Engineering (`Slide Sets 4, 5` & `Non Functional Requirements` Handout)  
> **Standard:** IEEE-Style Requirements Structure (`shall` = mandatory; `should` = desirable)

---

## 1. The 7-Step Requirements Engineering Pipeline (*Slide Set 5*)

| Step | Activity | Concrete Realization in Project |
|---|---|---|
| **1. Inception** | Establish problem scope, stakeholders, economic incentive, and feasibility | Quantified volatile wholesale CAISO SP15 arbitrage challenge (midday negative prices vs. evening scarcity up to `$1,000/MWh` cap, `$107.43/MWh` in test slice) and asymmetric FDI spoofing damage (`-28.38%` on Q-learning under sinusoidal waves). |
| **2. Elicitation & QFD** | Gather stakeholder needs and prioritize via **Quality Function Deployment (QFD)** | Applied Function, Information, and Task deployment separating **Normal**, **Expected**, and **Exciting** requirements (Section 1.1 below). |
| **3. Elaboration** | Build technical analysis models (scenarios, DFDs, class/state diagrams) | Refined into 6 DFD processes, 9 UML diagrams (`docs/03` & `docs/04`), mathematical Eq. `(1)`–`(16)` (`paper/FINAL.tex`). |
| **4. Negotiation** | Reconcile conflicting non-functional requirements under finite resources | Resolved precision–recall asymmetry (`conservative_threshold` at `99%` val precision to eliminate clean-data cost), and latency vs. ensemble size (`5`-seed GRU-AE = `24.8 ms` < `0.0083%` of 5-min RTD). |
| **5. Specification** | Document verifiable FRs, NFRs, Domain Constraints, and interfaces | Formalized in Sections 2–4 below using `shall`/`should` conventions. |
| **6. Validation** | Audit requirements for consistency, completeness, realism, and testability | Verified against the Validation Checklist (Section 5) and automated assertions in `tests/test_pipeline.py`. |
| **7. Req. Management** | Track requirement changes across versions and code artifacts | Managed via Git revisions, `paper/revision_checklist.md`, and the end-to-end **RTM** (Section 6). |

### 1.1 QFD Requirement Prioritization (*Slide Set 5, pp. 7–8*)
- **Normal Requirements (Explicitly Requested):**
  - Download/ingest CAISO DAM LMPs (`SP15`, `NP15`, `ZP26`) and 4 AS reserves (`RegUp`, `RegDown`, `Spin`, `NonSpin`).
  - Optimize 10 MW / 10 MWh battery arbitrage using anomaly-aware Q-learning alongside Rolling LP and heuristic baselines.
  - Detect and mitigate Naive, Adaptive, and Sinusoidal spoofing attacks prior to dispatch.
- **Expected Requirements (Implicit Engineering Necessities):**
  - Strict no-lookahead causality in every feature, ranker, normalizer, and dispatch decision.
  - Strict conservation of energy and converter power ratings ($0 \le E_t \le C$, $P^{\text{dis}} \cdot P^{\text{ch}} = 0$).
  - Disjoint chronological `Training` / `Validation` / `Primary Test Window` splits (`0` cross-split leakage).
- **Exciting Requirements (High-Impact Differentiators):**
  - Analytical derivation and empirical ablation of the asymmetric economic **break-even precision** $\bar{p}^*$ (`XGBoost 0.513` vs. `|z|>k 0.952`).
  - Zero clean-data overhead (`0.0% ± 0.0%`) under 99%-calibrated spoofing defense.
  - Closed-form 4-product ancillary service reserve co-optimization lifting test revenue to `$322,137 ± $6,266` (`+17.0%` over heuristic).
  - Full 12-pair cross-attack transfer matrix exposing `-25.9%` negative Rolling LP transfer under Naive -> Adaptive ramps.

---

## 2. Functional Requirements (`FR`)

| ID | Mandatory / Desirable | Specification Statement |
|---|---|---|
| **FR-01** | Mandatory (`shall`) | The system **shall** ingest CAISO OASIS DAM hourly LMPs (`TH_SP15_GEN-APND`, `TH_NP15_GEN-APND`, `TH_ZP26_GEN-APND`) and four ancillary reserve prices (`RegUp`, `RegDown`, `Spin`, `NonSpin`) via `scripts/pull_prices.py` and `src/data.py`. |
| **FR-02** | Mandatory (`shall`) | The system **shall** convert UTC timestamps to Pacific Time (`America/Los_Angeles`), truncate before post-outage gaps (`2026-03-16 23:00:00` for unified benchmark = `27,840 h`), and linearly interpolate short missing gaps cleanly. |
| **FR-03** | Mandatory (`shall`) | The system **shall** enforce strictly ordered disjoint temporal splits: Training (`2023-01-12` to `2024-12-31`, `17,280 h`), Validation (`2025-01-01` to `2025-06-30`, `4,344 h`), and Primary Test Window (`2025-07-01` to `2026-03-16`, `6,216 h`). |
| **FR-04** | Mandatory (`shall`) | The feature builder (`src/features.py`) **shall** construct 17 strictly causal telemetry features (`FEATURE_COLS`) and a causal historical expectation `expected_price_causal()` using only observations at timestamps $\le t$. |
| **FR-05** | Mandatory (`shall`) | The pattern-scoring engine **shall** train unsupervised detectors on non-overlapping midnight-aligned 24-hour blocks using training-only min-max normalization (`GRUAutoencoder`, `LSTMAutoencoder`, `VAEModel`, `DDPMDetector`, `GNNAutoencoder`, `MV-LSTM`, and `iForest`). |
| **FR-06** | Mandatory (`shall`) | The scoring normalizer **shall** transform raw reconstruction errors into `[0, 1]` using strictly causal training empirical CDF ranks (`causal_rank`) or training quantiles (`TrainStats`). |
| **FR-07** | Mandatory (`shall`) | The discrete tabular Q-learning controller **shall** map states $(p_z, a_{\text{flag}}, s_{\text{soc}})$ across `10 x 5 x 5 = 250` cells to charge/idle/discharge commands $\{-10, 0, +10\}\text{ MW}$ with $\alpha=0.15, \gamma=0.95$. |
| **FR-08** | Mandatory (`shall`) | The deterministic benchmark dispatcher (`src/dispatch.py` / `run_unified_benchmark.py`) **shall** solve finite-horizon 24-hour Rolling LP optimization via `scipy.optimize.linprog(..., method="highs")` alongside Clairvoyant LP, Quantile Heuristic, and DQN baselines. |
| **FR-09** | Mandatory (`shall`) | All dispatch controllers **shall** pass requested powers through `simulate_step_clip` ensuring converter bounds $[0, P_{\max}]$, energy bounds $[0, C]$, one-way efficiencies, and mutual exclusion ($P^{\text{ch}} \cdot P^{\text{dis}} = 0$). |
| **FR-10** | Mandatory (`shall`) | When reserve co-optimization is active, the allocator (`allocate_hourly_reserves_exact`) **shall** commit feasible capacities across `RegUp`, `RegDown`, `Spin`, and `NonSpin` subject to power and 1-h energy headroom constraints. |
| **FR-11** | Mandatory (`shall`) | The attack simulator (`src/attack.py`) **shall** deterministically generate `Naive` pulses, `Adaptive` raised-cosine ramps, and `Sinusoidal` wave injections for seeded evaluation while preserving true settlement prices (`p_true`) for honest realized accounting. |
| **FR-12** | Mandatory (`shall`) | The XGBoost defense pipeline (`src/classify.py`) **shall** screen Stage-1 flagged telemetry using `conservative_threshold(..., target_precision=0.99)` tuned strictly on Validation and replace confirmed spoofed observations with causal expectations prior to dispatch. |
| **FR-13** | Mandatory (`shall`) | The break-even analyzer (`scripts/run_breakeven.py` / `run_unified_benchmark.py`) **shall** isolate marginal `$/TP` saved and `$/FP` lost by counterfactual ablation to compute $\bar{p}^*$ for both XGBoost ($F_1$-opt.) and robust-$z$ rules. |
| **FR-14** | Mandatory (`shall`) | The transfer benchmark (`scripts/run_transfer.py` / `run_unified_benchmark.py`) **shall** evaluate 12 `(source -> target)` single-source and leave-one-out multi-source combinations on unseen target attack families. |
| **FR-15** | Should (`should`) | The evaluation suite (`src/evaluate.py`) **should** compute non-parametric bootstrap confidence intervals, Welch's $t$-test, Mann–Whitney $U$, and $F$-test / Levene statistics across `SEEDS = [0..4]`. |
| **FR-16** | Mandatory (`shall`) | The figure pipeline (`scripts/regenerate_unified_figures.py`) **shall** generate all 7 manuscript figures directly from `artifacts_v3/*.json` at `600 DPI` with zero hardcoded metric values. |

---

## 3. Domain Requirements (`DR`)

| ID | Specification | Mathematical / Physical Governance |
|---|---|---|
| **DR-01** | **Wholesale CAISO Co-Optimization** | Market surplus equals $\sum_t [p_t(P_t^{\text{dis}}-P_t^{\text{ch}}) + \sum_{k \in \text{AS}} p_t^k C_t^k - c_{\text{fee}}(P_t^{\text{dis}}+P_t^{\text{ch}}) - c_{\text{deg}}(P_t^{\text{dis}}/\eta_{\text{dis}})]\Delta t$, with $c_{\text{fee}}=\$0.50/\text{MWh}$, $c_{\text{deg}}=\$2.50/\text{MWh}$. |
| **DR-02** | **Battery Physics & Terminal Valuation** | Rated at $P_{\max}=10\text{ MW}$, $C=10\text{ MWh}$, $E_0=5.0\text{ MWh}$, $\eta_{\text{ch}}=\eta_{\text{dis}}=\sqrt{0.80}\approx 0.894$ (unified v3 benchmark; `0.90` in `v2` modular config). Terminal stored energy settles at $\bar{p}_{\text{test}}\eta_{\text{dis}} E_T$. |
| **DR-03** | **Statistical Proxy Label Definition** | Since unspoofed CAISO DAM streams lack human ground-truth market-stress labels, extreme excursions follow $|r_{z,t}| > 4$ or outside `[0.5th, 99.5th]` training quantiles (`234 h` = `3.76%` of Primary Test Window). |
| **DR-04** | **Causal Dispatch Guarantee** | Dispatch decisions at hour $t$ consume only `p_dec[<=t]`, whereas profit settlement evaluates actions honestly against unperturbed `p_true[t]`. |
| **DR-05** | **Economic Break-Even Criterion** | Sanitization adds positive net surplus iff operating precision $p > p^* = |v_{\text{FP}}| / (|v_{\text{FP}}| + v_{\text{TP}})$ for $v_{\text{FP}} < 0 < v_{\text{TP}}$. |

---

## 4. Non-Functional Requirements (`NFR`) — 9 Classifications (*NFR Handout*)

Every requirement below covers an explicit classification from the course *Non Functional Requirements* specification and is stated as a **verifiable quantitative criterion**:

| ID | NFR Classification (*Course Handout*) | Verifiable Requirement Statement | Verification Method & Observed Evidence |
|---|---|---|---|
| **NFR-01** | **Access Security** *(Product)* | The telemetry pipeline **shall** quarantine synthetic FDI price injections via calibrated two-stage classification before state construction, maintaining $0.0\%$ clean-data overhead ($\pm 0.0\%$) and recovering $\ge 50\%$ Rolling LP sinusoidal losses and $\ge 75\%$ Q+GRU-AE sinusoidal losses. | Verified by `adv_results.json`: `0.0%` clean overhead, `+56.3%` LP & `+79.6%` Q+GRU-AE sinusoidal recovery. |
| **NFR-02** | **Accessibility** *(Product / Reporting)* | Generated visual artifacts (`figs/*.png`, `docs/diagrams/*.png`) **shall** preserve color-vision-deficiency distinguishability by pairing distinct line styles/markers (`solid`, `dashed`, `dash-dot`, `dotted`) and explicit numeric annotations alongside colors, rendered at $\ge 300\text{ DPI}$ (`600 DPI` paper plots). | Visually verified across all 7 IEEE figures (`paper/*.png`) and 9 SE diagrams (`docs/diagrams/*.png`). |
| **NFR-03** | **Availability** *(Operational)* | The offline analytics and dispatch pipeline **shall** operate `100%` independently of live external network uptime whenever local caches (`data_cache/merged_df_clean.csv.gz`) exist, gracefully falling back without halting batch execution. | `src/data.py` & `load_unified_data()` execute completely offline from compressed gzip cache (`27,840 h`). |
| **NFR-04** | **Confidentiality & Privacy** *(Product / Process)* | Public CAISO OASIS ingestion **shall** require zero private user credentials, API tokens, or PII, and source files **shall** contain zero hardcoded local user paths or machine identifiers. | Audited via regex across all `src/*.py` and `scripts/*.py` (`0` user/credential strings). |
| **NFR-05** | **Efficiency** *(Product — Latency & Memory)* | Per-hour causal feature extraction **shall** average $< 0.5\text{ ms/h}$ and single 24-h GRU-AE block scoring **shall** complete in $< 50\text{ ms}$ on CPU (representing $< 0.1\%$ of a 5-min RTD market interval). | Measured on i7-1355U (16 GB): `0.055 ms/h` features, `4.96 ms` single GRU-AE (`24.8 ms` 5-seed ensemble = `<0.0083%` of 5-min RTD). |
| **NFR-06** | **Integrity** *(Data & Causality)* | Monetary profits **shall** settle strictly on unperturbed `p_true` prices rather than spoofed observed telemetry; all features and `TrainStats` scalers **shall** yield bit-identical outputs on $t \le T_0$ when future prices $t > T_0$ are altered. | Verified continuously by `test_features_are_strictly_causal`, `test_train_stats_use_only_training_data`, and `test_attack_leaves_settlement_and_unflagged_hours_untouched`. |
| **NFR-07** | **Reliability** *(Robustness & Seed Stability)* | Anomaly-conditioned Q-learning **shall** eliminate DQN gradient divergence and achieve cross-seed profit standard deviation $< \$1,000$ across `SEEDS=[0..4]`, while automated unit tests achieve `100%` pass rate (`10/10`) with zero `NaN`/`Inf` exceptions on edge inputs. | `clean_results.json`: Q+GRU-AE SD = `$450` (`-83.0%` vs unconditioned `$2,645`); `test_pipeline.py`: `10/10 passed`. |
| **NFR-08** | **Usability** *(Operator Experience)* | Experiment runners **shall** expose standardized CLI entry points (`--stage`, `--attack`, `--seeds`, `--pairs`) with built-in `--help` documentation, automated cache error instructions, and concise tabular console summaries. | Verified `--help` and error guidance across `run_unified_benchmark.py`, `run_experiment.py`, `run_transfer.py`, and `pull_prices.py`. |
| **NFR-09** | **Modifiability** *(Maintainability)* | Physical battery parameters, attack parameters, detector bundles, and plots **shall** reside in decoupled modules (`src/config.py`, `src/detect.py`, `src/dispatch.py`, `scripts/regenerate_unified_figures.py`) such that figure/table text is never hardcoded into plotting logic and any detector swap leaves downstream LP/Q interfaces unchanged. | Confirmed: all 7 manuscript figures regenerate dynamically from `artifacts_v3/*.json`; legacy prototypes cleanly isolated under `archives/`. |

### 4.1 Organizational & External Constraints (*Slide Set 4, pp. 12–13*)
- **Organizational Standards:** Publication formatting strictly complies with `IEEEtran` two-column specification (`Overfull hbox: 0`) and reproducible open-science guidelines (`requirements.txt`, MIT `LICENSE`).
- **External / Regulatory Constraints:** All market data ingestion respects CAISO OASIS public rate limits (`chunk_days`, `sleep`, retry backoff in `scripts/pull_prices.py`) and market price cap structures (`$1,000/MWh`).

### 4.2 Requirement Interactions & Trade-Offs (*Slide Set 4, p. 18*)
1. **Precision (`NFR-01`) vs. Recall on Novel Ramps:** Increasing the classifier decision threshold to enforce `99%` validation precision protects clean profit (`0.0%` overhead), but lowers recall on subtle unfamiliar adaptive ramps (`0.358` in `Naive -> Adaptive`), creating `-25.9%` negative LP transfer.
2. **Reliability (`NFR-07`) vs. Peak Aggressiveness (`FR-07`):** State discretization (`250` cells) + GRU-AE conditioning cuts profit variance by `83.0%` (`$450` SD) and cycle wear by `24.0%`, sacrificing upside vs. `Rolling LP` in energy-only arbitrage (`$12,135` vs `$48,135`) while unlocking superior `+17.0%` revenue under 4-product reserve co-optimization (`$322,137`).

---

## 5. Requirements Validation Checklist (*Slide Set 5, pp. 25–27*)
- **Consistency Check:** Every parameter (`10 MW`, `10 MWh`, `eta=sqrt(0.80)`, `$0.50/MWh`, `$2.50/MWh`, `27,840 h`, `234 proxy flags`) aligns verbatim across `run_unified_benchmark.py`, `artifacts_v3/`, `README.md`, and `paper/FINAL.tex`. (`v2` difference in `src/config.py` `eta=0.90` is explicitly documented.)
- **Completeness Check:** Ingestion, cleaning, causal feature engineering, 7 anomaly detectors, 4 dispatch controllers, 4-product AS reserves, 3 attacks, break-even analysis, and transfer testing are all specified.
- **Verifiability Check:** All 16 FRs, 5 DRs, and 9 NFRs map to runnable code/test assertions (Section 6).

---

## 6. Requirements Traceability Matrix (`RTM`)

| Req. ID | Summary | Source Module / File(s) | Test Case / Verification | Verified Artifact / Evidence |
|---|---|---|---|---|
| `FR-01, FR-02, FR-03` | CAISO load, PT align, disjoint splits | `scripts/pull_prices.py`, `src/data.py`, `run_unified_benchmark.py:load_unified_data` | `TC-01` (`test_splits_are_disjoint_and_ordered`) | `clean_results.json` (`27,840 h`) |
| `FR-04, NFR-06` | 17 causal features & expected price | `src/features.py` (`build_causal_features`, `expected_price_causal`) | `TC-02, TC-03` (`test_features_are_strictly_causal`, `test_feature_pipeline_resilience_to_edge_cases`) | `0.055 ms/h` latency; `0` leak |
| `FR-05, FR-06` | Unsupervised detectors & causal rank | `src/detect.py`, `run_unified_benchmark.py` (`GRUAutoencoder`, `causal_rank`) | `TC-04` (`test_train_stats_use_only_training_data`) | `0.978` GRU-AE AUROC (`32` alerts) |
| `FR-07, NFR-07` | Anomaly-conditioned Q-learning & DQN | `run_unified_benchmark.py` (`train_tabular_q`, DQN ablation) | `TC-11` (5-seed statistical tests) | `$12,135 ± $450` (`+75.1%`, $p=0.0108$) |
| `FR-08, FR-09, DR-02` | Rolling LP, Heuristic & physics clipping | `src/dispatch.py` (`rolling_dispatch`, `_solve_block`), `simulate_step_clip` | `TC-05, TC-06` (`test_dispatch_respects_battery_physics`, `test_battery_feasible_power_limits_under_efficiency`) | Rolling LP `$48,135`; Clipping exact |
| `FR-10, DR-01` | 4-product CAISO AS reserve co-opt | `run_unified_benchmark.py` (`allocate_hourly_reserves_exact`) | `TC-12` (Headroom conservation check) | `$322,137 ± $6,266` (`+17.0%`) |
| `FR-11, FR-12, NFR-01` | Attacks & calibrated XGBoost sanitizer | `src/attack.py`, `src/classify.py`, `src/dispatch.py:defend_by_price_correction` | `TC-07, TC-08, TC-10` (`test_attack_*`, `test_constrained_defence_*`) | `0.0%` overhead; `+79.6%` Q sinus. rec. |
| `FR-13, DR-05` | Break-even precision $p^*$ ablation | `scripts/run_breakeven.py`, `run_unified_benchmark.py` | `TC-09` (`test_breakeven_precision_neutrality`) | XGBoost $p^*=0.513 < 0.837$; `|z|`: $0.952 > 0.790$ |
| `FR-14` | 12-pair cross-attack transfer matrix | `scripts/run_transfer.py`, `run_unified_benchmark.py` | `TC-13` (`Naive -> Adaptive` check) | `-25.9%` LP transfer verified |
| `FR-15, FR-16, NFR-02` | Statistical tests & 600-DPI figures | `src/evaluate.py`, `scripts/regenerate_unified_figures.py` | `TC-14, TC-15` (Script execution + visual inspect) | All 7 PNGs + `FINAL.pdf` (`0` overfull) |
