# Anomaly-Aware Battery Energy Arbitrage Using Recurrent Autoencoders and Q-Learning

[![IEEE Paper](https://img.shields.io/badge/IEEE-Transactions-blue.svg)](paper/FINAL.tex)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-green.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This repository contains the official, leak-free, reproducible codebase and manuscript for **"Anomaly-Aware Battery Energy Arbitrage Using Recurrent Autoencoders and Q-Learning"**.

The framework separates three operational roles in strict causal order:
1. **XGBoost telemetry screening:** Evaluates incoming price feeds with 17 causal features and sanitizes detected false-data-injection (FDI) attacks prior to dispatch state assembly.
2. **GRU autoencoder (GRU-AE) pattern scoring:** Scores non-overlapping 24-hour Day-Ahead Market (DAM) blocks using causal training-CDF reconstruction residuals (`LSTM-AE`, `MV-LSTM`, `GNN-AE`, `iForest`, `VAE`, and `DDPM` are benchmarked alongside).
3. **Tabular Q-learning dispatch & reserve co-optimization:** Selects discrete charge/idle/discharge actions over anomaly-conditioned states, subject to 10 MW / 10 MWh physical clipping and optional four-product CAISO ancillary service reserve co-optimization.

---

## Repository Structure

```text
battery-storage-optimization-energy-ancillary/
├── src/                                  # Modular causal pipeline & unit-tested primitives
│   ├── config.py                         # Baseline v2 module constants & splits
│   ├── data.py                           # CAISO cache loader & UTC -> America/Los_Angeles alignment
│   ├── features.py                       # 17 strictly causal telemetry features & expected price
│   ├── detect.py                         # Unsupervised detector bundle & TrainStats normalization
│   ├── classify.py                       # XGBoost classifier & conservative validation thresholding
│   ├── dispatch.py                       # 24-hour Rolling LP dispatcher (SciPy HiGHS)
│   ├── attack.py                         # Naive, Adaptive, and Sinusoidal attack generators
│   └── evaluate.py                       # Bootstrap CIs, recovery metrics & classification reports
├── scripts/                              # Canonical paper & data scripts
│   ├── run_unified_benchmark.py          # End-to-end benchmark producing artifacts_v3/
│   ├── regenerate_unified_figures.py     # Generates all 7 600-DPI IEEE figures from artifacts_v3/
│   ├── generate_course_diagrams.py       # Generates 9 DFD & UML engineering diagrams in docs/diagrams/
│   ├── pull_prices.py                    # CAISO OASIS LMP & AS market data downloader
│   ├── run_experiment.py                 # v2 modular experiment runner (uses src/config.py)
│   ├── run_breakeven.py                  # v2 break-even precision runner
│   └── run_transfer.py                   # v2 cross-attack transfer runner
├── tests/
│   └── test_pipeline.py                  # Causality, physical clipping & accounting guardrail tests
├── docs/                                 # Software Engineering & Design Documentation (UCS503/PSC292)
│   ├── README.md                         # Master SE documentation index
│   ├── 01_Process_Model_and_Agile_Backlog.md
│   ├── 02_Software_Requirements_Specification.md
│   ├── 03_Process_and_Data_Modeling_DFDs.md
│   ├── 04_UML_Analysis_and_Design_Models.md
│   ├── 05_Function_Points_and_Project_Planning.md
│   ├── 06_Test_Plan_and_Verification_Report.md
│   └── diagrams/                         # 300-DPI Level-0/1/2 DFDs & UML diagrams
├── paper/
│   ├── FINAL.tex                         # Canonical IEEE manuscript source
│   ├── FINAL.pdf                         # Compiled manuscript
│   ├── references.bib                    # BibTeX bibliography
│   └── *.png                             # 600-DPI embedded manuscript figures
├── figs/                                 # Mirror of generated 600-DPI figures
├── artifacts_v3/                         # Reproducible benchmark outputs backing FINAL.tex
├── data_cache/                           # Cached CAISO market data (excluded from git)
├── archives/                             # Historical notebook & draft scripts
├── requirements.txt
└── LICENSE
```

---

## Quick Start

### 1. Environment Setup
```bash
git clone https://github.com/k-keshav-aggarwal/battery-storage-optimization-energy-ancillary.git
cd battery-storage-optimization-energy-ancillary

python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Run Guardrail Tests
Verify strict feature causality, battery storage dynamics, physical power bounds, and economic accounting invariants:
```bash
python tests/test_pipeline.py
```

### 3. Reproduce Canonical Paper Results (`artifacts_v3/`)
Ensure CAISO market data is cached under `data_cache/` (see Section 4 below), then run the unified end-to-end benchmark:
```bash
python scripts/run_unified_benchmark.py --stage all
```
This evaluates all 7 detector families, tabular Q-learning state ablations, DQN, 24-hour Rolling LP, four-product reserve co-optimization, adversarial spoofing recovery, break-even precision, and the 12-pair cross-attack transfer matrix across Seeds 0–4 using the exact Section III parameters ($\eta_{\text{ch}} = \eta_{\text{dis}} = \sqrt{0.80}$, $P_{\max} = 10\text{ MW}$, $C = 10\text{ MWh}$, $c_{\text{fee}} = \$0.50/\text{MWh}$, $c_{\text{deg}} = \$2.50/\text{MWh}$) over 27,840 consecutive CAISO hours (Jan. 12, 2023 – Mar. 16, 2026 PT).

*(Note: `src/config.py` retains the earlier `v2` parameterization with $\eta = 0.90$ for the modular `run_experiment.py` and `tests/test_pipeline.py` suite; `scripts/run_unified_benchmark.py` explicitly overrides these constants to match the published manuscript.)*

### 4. Regenerate IEEE Figures (`figs/` and `paper/`)
All seven 600-DPI manuscript figures are generated directly from `artifacts_v3/` with zero hardcoded metrics:
```bash
python scripts/regenerate_unified_figures.py
```

### 5. Refresh CAISO Market Data
To download or refresh CAISO OASIS DAM LMPs (SP15, NP15, ZP26) and four ancillary service clearing prices into `data_cache/`:
```bash
python scripts/pull_prices.py --refresh
```
Note that `load_unified_data()` in `scripts/run_unified_benchmark.py` (matching `src/data.py`) forms the univariate market price column (`hourly["SP15"]`) as the three-hub hourly mean across `TH_NP15_GEN-APND`, `TH_SP15_GEN-APND`, and `TH_ZP26_GEN-APND`, while retaining individual hub series in `wide` for multi-hub spatial baselines (`MV-LSTM`, `GNN-AE`).

---

## Manuscript Compilation

To compile [paper/FINAL.tex](paper/FINAL.tex):
```bash
cd paper
pdflatex FINAL.tex
bibtex FINAL
pdflatex FINAL.tex
pdflatex FINAL.tex
```
*(Or using Tectonic from the repository root: `tectonic paper/FINAL.tex`.)*

---

## Contact

For questions regarding the manuscript or reproducibility artifacts, please contact Mukesh Singh (`msingh@thapar.edu`) or Keshav Aggarwal via the repository issue tracker.
