# 06. Software Test Plan, V-Model Verification & Validation Report

> **Course Alignment:** UCS503 Software Engineering (`Slide Set 2` 60/40 Testing Effort, `Slide Set 3` V-Model, `Slide Set 5` Validation)

---

## 1. Verification & Validation Strategy (V-Model Alignment)

In *Slide Set 2 (p. 8)* and *Slide Set 3 (p. 15)*, software verification aligns directly across abstraction levels via the **V-Model** and accounts for roughly **40% of total engineering effort**:

| Left Wing (Specification & Design) | Right Wing (Corresponding Verification Gate) | Concrete Project Test Gate |
|---|---|---|
| **Domain & Market Requirements (`SRS Section 2–3`)** | **System & Acceptance Validation** | Reproducible full-horizon run (`run_unified_benchmark.py --stage all`) + IEEE `FINAL.pdf` quantitative metric check |
| **High-Level Subsystem Flow (`DFD Level-1`, `Architecture`)** | **Integration & Pipeline Verification** | End-to-end `scripts/run_experiment.py`, `run_breakeven.py`, `run_transfer.py`, and figure generation (`regenerate_unified_figures.py`) |
| **Detailed Algorithm & Physics Contracts (`src/*.py`)** | **Unit, Invariant & White-Box Testing** | Automated causality, physics clipping, scaler isolation, and accounting invariants in [`tests/test_pipeline.py`](../tests/test_pipeline.py) |

---

## 2. White-Box & Black-Box Test Design Techniques

### 2.1 White-Box & Invariant Coverage
- **Statement & Branch Path Coverage:** Verified via `python -m compileall -f -q src scripts tests params.py` (`0` syntax errors / `0` escape warnings) and isolated tests exercising every edge branch in `simulate_step_clip`, `rolling_dispatch`, `build_causal_features`, and `ATTACKS`.
- **Causality Perturbation Invariant (`test_features_are_strictly_causal`):** Proves zero array mutation across $t \le t_0$ when prices at $t > t_0$ are overwritten with $+500$/MWh spikes or shifted globally.
- **Data-Leakage Isolation (`test_train_stats_use_only_training_data`):** Confirms `TrainStats` normalization depends solely on `tr_mask` samples.

### 2.2 Black-Box Equivalence Partitioning (EP) & Boundary Value Analysis (BVA)
| Input Domain | Valid Equivalence Partitions | Boundary Values Tested |
|---|---|---|
| **Battery Energy State $E_t$ (MWh)** | $[0, C]$ (`0.0` to `10.0 MWh`) | `E_t = 0.0` (discharge blocked), `E_t = C` (charge blocked), initial `E_0 = 0.5*C`, overloaded requests `P_req = 100 MW` clipped to `min(P_max, eta*E_t)` |
| **Price $z$-Score State Bins** | `10` bins across $[-3.0, +3.0]$ | `z = -3.0` (`bin 0`), extreme negative/solar spikes ($-\$13.51$/MWh clipped to `bin 0`), `$+1,000$/MWh` scarcity clipped to `bin 9` |
| **24-Hour DAM Sequence Blocks** | Integer multiples of `H = 24` hours (`midnight`-aligned) | Remainder hours when `n % 24 != 0`; `test_feature_pipeline_resilience_to_edge_cases` with constant price array, short `< 24 h` series, and single-step price jumps |
| **Detector Probability & Precision** | $p \in [0, 1]$, target precision `0.99` | Precision = `p*` (`test_breakeven_precision_neutrality` verifies net gain $= 0$ within solver tolerance) |

---

## 3. Master Test Case Specification Matrix (`TC-01` – `TC-16`)

| Test ID | Req. Link | Test Function / Verification Case | Expected Outcome | Latest Observed Status |
|---|---|---|---|---|
| **TC-01** | `FR-03` | `test_splits_are_disjoint_and_ordered` | `tr`, `va`, `te` mutually exclusive, exhaustive, chronologically strictly ordered (`TRAIN < VAL < TEST`) | **PASS** (`tests/test_pipeline.py`) |
| **TC-02** | `FR-04, NFR-06` | `test_features_are_strictly_causal` | Future price perturbation beyond cutoff produces `0.0` change in `FEATURE_COLS` and `expected_price_causal` up to cutoff | **PASS** (`tests/test_pipeline.py`) |
| **TC-03** | `FR-04, NFR-07` | `test_feature_pipeline_resilience_to_edge_cases` | Constant arrays (`std=0`), negative prices, and short series execute with `0` `NaN`/`Inf` outputs | **PASS** (`tests/test_pipeline.py`) |
| **TC-04** | `FR-06, NFR-06` | `test_train_stats_use_only_training_data` | Modifying non-training slice values alters zero fitted quantiles or normalized training scores | **PASS** (`tests/test_pipeline.py`) |
| **TC-05** | `FR-09, DR-02` | `test_dispatch_respects_battery_physics` | `rolling_dispatch` strictly satisfies `0 <= soc <= C`, converter bounds, and `p_ch * p_dis == 0` | **PASS** (`tests/test_pipeline.py`) |
| **TC-06** | `FR-09, DR-02` | `test_battery_feasible_power_limits_under_efficiency` | Full 10 MWh store delivers at most `eta * C / dt` (`< P_max` when `eta < 1`) | **PASS** (`tests/test_pipeline.py`) |
| **TC-07** | `FR-11, DR-04` | `test_attack_leaves_settlement_and_unflagged_hours_untouched` | `inject_naive` leaves unflagged indices bitwise identical and preserves true `p_true` settlement basis | **PASS** (`tests/test_pipeline.py`) |
| **TC-08** | `FR-11, FR-12` | `test_attack_is_costly_and_oracle_defence_recovers_most_of_it` | Attack strictly degrades undefended Rolling LP profit; oracle expectation replacement recovers majority of loss | **PASS** (`tests/test_pipeline.py`) |
| **TC-09** | `FR-13, DR-05` | `test_breakeven_precision_neutrality` | Weighted balance of TP savings and FP losses equals `0` at exact analytical $p^*$ | **PASS** (`tests/test_pipeline.py`) |
| **TC-10** | `FR-12, DR-04` | `test_constrained_defence_cannot_beat_the_unattacked_optimum` | Realized defended LP profit $\le$ unattacked clairvoyant dispatch value on `p_true` | **PASS** (`tests/test_pipeline.py`) |
| **TC-11** | `FR-07, NFR-07` | 5-Seed Q+GRU-AE Statistical & Cycling Audit (`clean_results.json`) | Significant energy profit gain (`+75.1%`, Welch $p=0.0108$) and SD reduction (`-83.0%`, $F_{4,4}=34.60, p=0.0046$) | **PASS** (`artifacts_v3/clean_results.json`) |
| **TC-12** | `FR-10, DR-01` | 4-Product Reserve Headroom Audit (`allocate_hourly_reserves_exact`) | `$322,137 ± $6,266` total co-opt surplus (`+17.0%` vs heuristic `$275,280`) obeying Eq. `(4)`–`(7)` | **PASS** (`artifacts_v3/clean_results.json`) |
| **TC-13** | `FR-14` | `12`-Pair Cross-Attack Transfer Audit (`adv_results.json`) | All 12 `(source -> target)` pairs across Seeds `0..4` match Table VI and Fig. 7 verbatim | **PASS** (`artifacts_v3/adv_results.json`) |
| **TC-14** | `NFR-05` | Real-Time Execution Latency Benchmark | Feature extraction `0.055 ms/h`; single 24-h GRU-AE `4.96 ms` (`24.8 ms` 5-seed ensemble $< 0.0083\%$ of 5-min RTD) | **PASS** (`clean_results.json`) |
| **TC-15** | `FR-16, NFR-02` | Dynamic 600-DPI Figure & Course Diagram Rendering | `regenerate_unified_figures.py` & `generate_course_diagrams.py` exit `0`; visually inspected all PNGs | **PASS** (`figs/`, `paper/`, `docs/diagrams/`) |
| **TC-16** | `NFR-09` | Codebase Compile, Import Check & LaTeX Publication Audit | `compileall` exits `0` (`0` warnings); active scripts run `--help`/exit cleanly; `tectonic FINAL.tex` compiles with `Overfull hbox: 0` | **PASS** (`paper/FINAL.pdf`, `10` pages) |

---

## 4. Verification Execution Summary
- **Unit Test Suite (`python tests/test_pipeline.py`):** **10 / 10 passed** (`0` failures, `0` skipped).
- **Syntax & Bytecode Verification (`python -m compileall -f -q src scripts tests params.py`):** **Exit Code 0**, zero `SyntaxWarning` messages.
- **IEEE Manuscript Compilation (`tectonic paper/FINAL.tex`):** **Exit Code 0**, `10 pages`, `Overfull hbox: 0`, zero missing or unused BibTeX entries.
- **Residual Known Limitation (Documented Explicitly, Not a Defect):** Under cross-attack transfer from `Naive` or `Sinusoidal` training onto unseen smooth `Adaptive` ramps (`TC-13`), 99%-precision recall drops (`0.150–0.358`), yielding negative Rolling LP recovery (`-25.9%`, `-17.3%`). This out-of-distribution failure mode is explicitly characterized as a core empirical finding in *Paper Section V-D & VI-C*.
