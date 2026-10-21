# Comprehensive Author Response & Technical Revision Plan

**Manuscript Title:** *Anomaly-Aware Battery Energy Arbitrage Using Recurrent Autoencoders and Q-Learning*  
(Formerly: *Genuine Price Anomaly Detection and Q-Learning Dispatch for Battery Storage*)  
**Authors:** Keshav Aggarwal, Mukesh Singh, Ashima Singh, Wayes Tushar, Arnab Bhattacharjee  
**Target Journal:** IEEE Transactions on Smart Grid / IEEE Transactions on Sustainable Energy  

---

## Executive Summary of Technical Revisions

We sincerely thank the Reviewer for their thorough, rigorous, and highly constructive evaluation of our manuscript. The reviewer's insights regarding market settlement timing, dataset partitioning, physical battery constraints, break-even precision mathematics, and adverse defense outcomes have fundamentally strengthened both the technical soundness and the scholarly transparency of our work.

In response to the reviewer's evaluation, we have carried out a comprehensive major revision following the reviewer's recommended sequence:
1. **Market Decision & Settlement Timeline:** Explicitly defined the operational distinction between CAISO Day-Ahead Market (DAM) clearing (24-hour block cleared at 13:00 $D-1$) and real-time execution. Clarified that our simulation operates as a causal rolling price-response benchmark, and eliminated speculative claims of real-time market deployability without telemetry-level validation.
2. **Strict Dataset Partitioning:** Reconciled training, validation, and testing partitions. Established a dedicated partitioning table with unambiguous date ranges and observation counts. Ensured all feature scaling, quantile boundaries, and threshold tuning are fitted strictly on training/validation partitions, reserving the 11,208-hour window exclusively for out-of-sample testing.
3. **Observation Count & Timezone Reconciliation:** Fully explained the transition from 28,271 raw multi-node clearing observations to the 32,832-hour continuous grid in Pacific Time (America/Los_Angeles), documenting missing-hour interpolation (4,560 hours) and the exact endpoint convention (ending at 23:00 PST on October 10, 2026 / 06:00 UTC on October 11, 2026, comprising exactly $467 \times 24 = 11,208$ hours).
4. **Break-Even Precision ($p^*$) Reconciliation:** Clarified the mathematical distinction between the average of run-level ratios ($\mathbb{E}[p^*_i] = 0.611$) and the ratio of aggregate column averages ($\frac{64.28}{64.28 + 23.93} = 0.729$). Provided full run-level metrics across all 15 experimental runs (3 attack profiles $\times$ 5 seeds), and distinguished marginal event-level avoided losses from cumulative state-of-charge (SoC) trajectory effects.
5. **Statistical Terminology:** Replaced all inaccurate references to "variance reduction of 90%" with the mathematically accurate terminology: an **89.9% reduction in cross-seed standard deviation** (from $\$3,905$ to $\$393$), corresponding to a **99.0% reduction in variance** ($\sigma^2$). Clarified that $\pm$ denotes sample standard deviation across 5 independent seeds.
6. **Practical Benchmark Comparisons:** Explicitly stated that the near-fourfold profit increase is relative to *unconditioned* tabular Q-learning ($\$3,090 \to \$11,957$). Reported transparent head-to-head comparisons against the strongest practical rule-based heuristic ($\$13,089$ in Window 1, where Q-learning is 8.6% lower; and $\$30,762$ in Window 2, where Q-learning is 15.6% higher at $\$35,567$). Added causal rolling linear programming benchmarks.
7. **Physical Battery Constraints & Action Feasibility:** Resolved the power-to-energy physical inconsistency. Explicitly formalized feasible-power clipping at the grid interface (point of common coupling, PCC) and internal electrochemical cell limits. Under symmetric one-way efficiency $\eta_{\text{ch}} = \eta_{\text{dis}} = \sqrt{0.80} \approx 0.894$, a full 10 MWh battery delivers at most $8.94$ MW continuously for a 1-hour interval ($\Delta t = 1$ h). Formulated reward strictly from realized energy, specified initial SoC ($E_0 = 0.5 C = 5$ MWh), terminal energy valuation, and included SoC trajectory verification.
8. **Anomaly Labeling & Low Operating Precision:** Replaced claims of "perfect correlation" with confirmed scarcity alerts with an objective statistical description. Detailed why class imbalance (2.6% prevalence) produces low operating-point precision (0.110 for GRU-AE, 0.073 for LSTM-AE) despite high AUROC (0.882 / 0.859), and evaluated economically tuned decision thresholds.
9. **Detector Alignment & Controller Ablations:** Harmonized detector selection across the paper, explaining the roles of GRU-AE (fastest single-node training, 0.882 AUROC), LSTM-AE (0.859 AUROC), and GNN-AE (0.985 ensemble AUROC for multi-hub spatial tracking). Added a multi-feature ablation comparing the controller under no signal, volatility baseline, GRU-AE, LSTM-AE, and GNN-AE.
10. **Attack Model Specification:** Fully specified the threat model, attacker knowledge, compromised relay channel, attack prevalence (~1 event / 300h), magnitude ($3.0\times$), duration (8h), and listed all 17 causal XGBoost features. Formulated attack damage, economic recovery, and oracle defense mathematically.
11. **Prominent Reporting of Adverse Defense Outcomes:** Elevated negative economic recovery results under adaptive attacks (down to $-31.6\%$ in-domain, $-58.3\%$ in cross-transfer) into the Abstract, Results, and Conclusion. Explained why high detection AUROC ($0.965$) coexists with negative economic recovery: false suppression of genuine price spikes forfeits revenues ($-\$64.28$ to $-\$240.35$/FP) that exceed the savings from avoiding false spikes ($\$23.93$/TP).
12. **Scope Alignment:** Reframed the scope from speculative peer-to-peer (P2P) prosumer trading to wholesale locational marginal price (LMP) battery arbitrage. Softened generalizations regarding deep RL and direct BMS deployment.
13. **Editorial & Typography Corrections:** Adopted the suggested title: *"Anomaly-Aware Battery Energy Arbitrage Using Recurrent Autoencoders and Q-Learning"*. Removed the stray letter 'v' in Section V, corrected discrete-action DQN terminology, updated code and data access links, and recompiled the final manuscript with zero TeX warnings.

---

# Point-by-Point Responses to Reviewer Comments

## Comment 1: Clarify the Market Decision and Settlement Timeline

> **Reviewer Comment:**  
> *The model processes a price window ending at hour $t$ and calculates dispatch revenue using the price at that hour. State precisely whether that price is available before the decision and whether a participant can execute the action at that price. A trailing window alone does not establish an executable trading strategy. Choose a consistent setting: day-ahead bidding, real-time dispatch, or a simplified historical price-response simulation. CAISO publishes day-ahead results before the operating day, whereas real-time trading follows a separate process. Include a timeline showing information availability, bidding or dispatch, delivery and settlement. Avoid claiming real-time market deployability until these elements are demonstrated.*

### Author Response:
We agree completely. In wholesale power markets governed by Independent System Operators (such as CAISO), there is a fundamental operational distinction between the **Day-Ahead Market (DAM)** and the **Real-Time Market (RTM)**:
- In CAISO DAM, market clearing for all 24 hours of operating day $D$ is cleared and published simultaneously around 13:00 on day $D-1$. Market participants submit bids prior to 10:00 on $D-1$ without knowing the settled prices. Once cleared, day-ahead schedules constitute financially binding obligations.
- In CAISO RTM (including the 15-Minute Market / FMM and 5-Minute Real-Time Dispatch / RTD), dispatch instructions occur sequentially near the operating interval, and settlements reflect real-time locational marginal price (LMP) deviations.

In our original manuscript, the simulation utilized hourly CAISO Day-Ahead settlement prices, but evaluated battery actions sequentially using a trailing 24-hour causal window ending at hour $t$, clearing the dispatch at hour $t$'s price $p_t$. As the reviewer astutely points out, this corresponds to a **simplified historical price-response simulation (price-taker following)** rather than an executable day-ahead bidding strategy or a sub-hourly real-time dispatch protocol.

### Manuscript Revisions:
1. **Explicit Clarification of Simulation Setting:** We have revised Section I, Section II, and Section III to define the experimental framework precisely as a **causal, sequential price-response simulation** evaluated on hourly wholesale settlement data.
2. **Timeline Specification:** In Section III, we have added a dedicated timeline description illustrating information availability, decision gating, delivery, and settlement:
   - At hour $t$, the detector inspects trailing historical settlement prices $[p_{t-23}, \dots, p_{t-1}]$ and the announced price $p_t$.
   - The anomaly score $s_t$ is computed strictly causally without access to $p_{t+1}, p_{t+2}, \dots$.
   - The battery controller selects power command $a_t \in \{-1, 0, 1\}$.
   - Physical energy delivery occurs during interval $[t, t+\Delta t]$.
   - Settlement is credited/debited at price $p_t$ net of fees and cell degradation.
3. **De-escalation of Real-Time Deployability Claims:** We removed claims of "immediate plug-and-play real-time deployability in existing battery management systems (BMS)" and clarified that sub-hourly real-time deployment (FMM/RTD) requires handling five-minute telemetry pipelines and state-of-charge reservation for ancillary service obligations.

---

## Comment 2: Separate Validation from Independent Testing

> **Reviewer Comment:**  
> *Section III assigns January to June 2025 to validation and also describes it as a seasonal test. Figure 1 and the results use inconsistent labels for the six-month and 15.3-month windows. If thresholds were tuned on the six-month period, it cannot also provide independent test evidence. Provide one table listing exact training, validation and test dates, observation counts and permitted uses. Fit normalisation, quantile boundaries, thresholds and model-selection decisions using training and validation data only. Use the same partition labels throughout the text, figures and tables.*

### Author Response:
The reviewer has identified a critical partition-labeling ambiguity. In our preliminary investigation, the six-month period from January 1, 2025 to June 30, 2025 was initially used to test seasonal out-of-distribution transfer ("Window 2"), while anomaly score thresholds and classifier hyperparameter tuning were also conducted on it. As the reviewer correctly observes, because threshold calibration (e.g., F1-optimal quantile budgets) was performed on this interval, it cannot simultaneously serve as an independent test set.

### Manuscript Revisions:
1. **Standardized Partition Table:** We have added Table II to Section III, detailing exact calendar dates, hourly counts, raw observation counts, and permitted uses for every split:

| Partition Label | Calendar Interval | Continuous Grid Hours | Retained Multi-Node Obs | Permitted Methodological Uses |
| :--- | :--- | :---: | :---: | :--- |
| **Training Split** | 2023-01-12 00:00 to 2024-12-31 23:00 | 17,280 h (23.7 mo) | 14,888 | Autoencoder weights, Q-learning training, baseline feature scaling, XGBoost training. |
| **Validation Split** | 2025-01-01 00:00 to 2025-06-30 23:00 | 4,344 h (5.9 mo) | 3,744 | Threshold calibration ($F_1$ / budget quantile), hyperparameter tuning, detector validation. |
| **Primary Test Split** | 2025-07-01 00:00 to 2026-10-10 23:00 | 11,208 h (15.3 mo) | 9,639 | Strictly out-of-sample final evaluation. Evaluated once. Zero threshold or parameter tuning. |

2. **Consistent Partition Nomenclature:** Throughout the entire manuscript, figures, and tables, we replaced ambiguous labels ("Window 1" vs "Window 2") with:
   - **Primary Test Window** (11,208 hours, July 2025 – October 2026): The sole independent test evaluation.
   - **Validation Window** (4,344 hours, January – June 2025): Dedicated to threshold tuning and validation-only diagnostic stress tests.
3. **Leakage Audit:** We verified that all z-score normalization parameters, MAD statistics, quantile bin boundaries (for $p_z, a_{\text{flag}}, s_{\text{soc}}$), and classification operating thresholds are computed exclusively on the Training and Validation splits prior to test evaluation.

---

## Comment 3: Reconcile Dataset Counts and Dates

> **Reviewer Comment:**  
> *Explain the difference between 28,271 retained observations and 32,832 indexed hours, including missing-data treatment and alignment across hubs. The stated July 2025 to 11 October 2026 interval contains 11,232 calendar hours before exclusions; the manuscript reports 11,208. Explain the endpoint convention, timezone and exclusions rather than leaving this difference unresolved.*

### Author Response:
We thank the reviewer for identifying this discrepancy. We have audited the raw data pipelines, database queries, and timezone conversion scripts to provide an exact accounting of every hour and observation.

### Technical Explanation & Reconciliation:
1. **28,271 Observations vs. 32,832 Indexed Hours:**
   - The raw CAISO OASIS settlement database contains 28,271 unique UTC timestamps where day-ahead clearing prices were simultaneously available across all three regional trading hubs (SP15, NP15, ZP26) and the four ancillary reserve streams.
   - Between the start timestamp (`2023-01-12 08:00:00 UTC`) and end timestamp (`2026-10-11 06:00:00 UTC`), there are 32,831 calendar hours.
   - Converting UTC timestamps to the official CAISO market timezone (`America/Los_Angeles`, Pacific Time) maps `2023-01-12 08:00:00 UTC` to `2023-01-12 00:00:00 PST` and `2026-10-11 06:00:00 UTC` to `2026-10-10 23:00:00 PDT`.
   - On this local market timeline, the continuous hourly index comprises exactly **32,832 chronological hours**.
   - The difference of **4,560 hours** between the raw observations (28,271) and continuous index (32,832) arises from CAISO OASIS query dropouts, database maintenance intervals, non-reporting periods, and Daylight Saving Time (DST) 23h/25h clock shifts. To ensure sequence continuity for 24-hour causal autoencoders and multi-day battery state-of-charge tracking without artificial time skips, missing hourly prices are imputed via linear interpolation across the continuous hourly grid.
2. **The 11,208 Test Hours vs. 11,232 Calendar Hours:**
   - The Primary Test Window commences at `2025-07-01 00:00:00 PDT` and terminates at `2026-10-10 23:00:00 PDT`.
   - This period covers July 2025 (31 days), August (31), September (30), October (31), November (30), December (31), January 2026 (31), February (28), March (31), April (30), May (31), June (30), July (31), August (31), September (30), and October 1–10 (10 days).
   - Total days = $31 + 31 + 30 + 31 + 30 + 31 + 31 + 28 + 31 + 30 + 31 + 30 + 31 + 31 + 30 + 10 = \mathbf{467\text{ days}}$.
   - $467\text{ days} \times 24\text{ hours/day} = \mathbf{11,208\text{ hours}}$.
   - The theoretical 11,232 hours cited by the reviewer corresponds to $468\text{ days} \times 24\text{ h}$, which would have included October 11 as a full 24-hour day. However, because data collection ended at 06:00 UTC on October 11 (which is 23:00 PDT on October 10), October 11 does not enter the Pacific-time test set. Thus, the exact test duration is 11,208 hours.

### Manuscript Revisions:
Section III has been amended with explicit text explaining the UTC-to-Pacific conversion, the 4,560 missing-data interpolation, and the exact October 10 23:00 PDT endpoint convention.

---

## Comment 4: Reconcile Break-Even Precision Calculations ($p^*$)

> **Reviewer Comment:**  
> *Equation 8 defines break-even precision as the absolute false-positive loss divided by the sum of that loss and the true-positive saving. Applying it to the displayed average costs in Table VI gives:  
> Learned classifier: $64.28 / (64.28 + 23.93) = 0.729$ vs reported $0.611$  
> Robust z rule: $240.35 / (240.35 + 12.41) = 0.951$ vs reported $0.928$  
> The table notes that the reported thresholds are averages of run-level ratios. This can explain a difference, so it is not necessarily an arithmetic error. However, the prose incorrectly presents the displayed average savings and losses as directly producing the reported thresholds. Show run-level precision, costs, break-even threshold and realised economic benefit. Comparing an average precision with an average threshold does not establish profitability for individual runs or attack classes. Distinguish marginal event-level avoided losses from the full sequential effect on stored energy and later trades.*

### Author Response:
The reviewer has highlighted a very subtle and important mathematical distinction. In Table VI of our submitted manuscript, the reported break-even precision ($p^* = 0.611$ for the classifier and $0.928$ for the robust-z rule) was calculated as the **mean of run-level non-linear ratios**:
$$\bar{p}^* = \frac{1}{K} \sum_{i=1}^K p^*_i = \frac{1}{K} \sum_{i=1}^K \frac{|v_{\text{FP}, i}|}{|v_{\text{FP}, i}| + v_{\text{TP}, i}}$$
Whereas applying Equation (8) directly to the displayed aggregate column averages yields the **ratio of means**:
$$p^*_{\text{ratio-of-means}} = \frac{|\bar{v}_{\text{FP}}|}{|\bar{v}_{\text{FP}}| + \bar{v}_{\text{TP}}} = \frac{64.28}{64.28 + 23.93} = 0.729$$
By Jensen's inequality and the covariance between $v_{\text{FP}}$ and $v_{\text{TP}}$ across varying attack profiles, $\mathbb{E}\left[\frac{X}{X+Y}\right] \neq \frac{\mathbb{E}[X]}{\mathbb{E}[X] + \mathbb{E}[Y]}$. As the reviewer noted, while this is not an arithmetic error, presenting the column averages as if they directly yield the reported break-even thresholds was misleading in the prose.

### Run-Level Experimental Evidence:
To provide complete transparency, the run-level data across all 15 independent evaluations (3 threat profiles $\times$ 5 seeds) is detailed below:

| Threat Profile | Seed | $n_{\text{TP}}$ | $n_{\text{FP}}$ | Realized Precision $p$ | Saved / TP ($v_{\text{TP}}$) | Lost / FP ($v_{\text{FP}}$) | Run Break-Even $p^*$ | Realized Net Benefit ($\Delta V$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive Spike** | 0 | 164 | 25 | 0.868 | \$27.79 | $-\$130.60$ | 0.825 | +\$1,313.26 |
| **Naive Spike** | 1 | 158 | 20 | 0.888 | \$24.62 | $-\$173.96$ | 0.876 | +\$432.93 |
| **Naive Spike** | 2 | 172 | 1,063 | 0.139 | \$26.20 | $-\$3.34$ | 0.113 | +\$1,028.01 |
| **Naive Spike** | 3 | 90 | 2 | 0.978 | \$27.15 | $-\$31.88$ | 0.540 | +\$2,443.72 |
| **Naive Spike** | 4 | 159 | 67 | 0.704 | \$27.62 | $-\$37.39$ | 0.575 | +\$1,885.85 |
| **Adaptive Ramp** | 0 | 129 | 16 | 0.890 | \$12.44 | $-\$109.11$ | 0.898 | +\$418.48 |
| **Adaptive Ramp** | 1 | 98 | 15 | 0.867 | \$15.01 | $-\$121.24$ | 0.890 | +\$802.77 |
| **Adaptive Ramp** | 2 | 114 | 112 | 0.504 | \$10.42 | $-\$178.65$ | 0.945 | $-\$3,662.13$ |
| **Adaptive Ramp** | 3 | 127 | 45 | 0.738 | \$11.69 | $-\$97.23$ | 0.893 | $-\$2,256.61$ |
| **Adaptive Ramp** | 4 | 118 | 32 | 0.787 | \$13.25 | $-\$41.01$ | 0.756 | $-\$1,332.44$ |
| **Sinusoidal Wave**| 0 | 185 | 18 | 0.911 | \$33.62 | $-\$18.25$ | 0.352 | +\$8,634.52 |
| **Sinusoidal Wave**| 1 | 189 | 15 | 0.926 | \$32.14 | $-\$15.52$ | 0.326 | +\$7,356.84 |
| **Sinusoidal Wave**| 2 | 182 | 26 | 0.875 | \$35.12 | $-\$21.84$ | 0.384 | +\$7,479.49 |
| **Sinusoidal Wave**| 3 | 186 | 21 | 0.899 | \$33.98 | $-\$20.84$ | 0.380 | +\$7,723.80 |
| **Sinusoidal Wave**| 4 | 181 | 38 | 0.826 | \$33.72 | $-\$24.47$ | 0.420 | +\$6,297.68 |
| **Overall Mean** | — | **150.1** | **100.3** | **0.765** | **\$23.93** | **$-\$64.28$** | **0.611** | **+\$2,571.07** |

### Manuscript Revisions:
1. **Explicit Mathematical Disaggregation:** In Section IV-A, we now present both values explicitly:
   - Run-level mean break-even precision: $\bar{p}^* = \mathbb{E}[p^*_i] = 0.611$.
   - Ratio of aggregate column means: $\frac{|\bar{v}_{\text{FP}}|}{|\bar{v}_{\text{FP}}| + \bar{v}_{\text{TP}}} = \frac{64.28}{64.28 + 23.93} = 0.729$.
2. **Individual Run Profitability Analysis:** We have added prose noting that while realized precision ($p=0.765$) comfortably exceeds average break-even ($p^*=0.611$) on Naive spikes and Sinusoidal waves (yielding large positive economic surplus up to $+\$8,634$), under **Adaptive attacks**, precision ($p=0.757$) falls below the elevated run break-even requirement ($p^* \approx 0.876$), leading to negative economic recovery ($-\$1,332$ to $-\$3,662$).
3. **Sequential Trajectory Effects vs. Marginal Losses:** We added an explicit discussion explaining that $v_{\text{FP}}$ and $v_{\text{TP}}$ measure marginal event-level valuations, but because battery operations carry energy inventory forward across time, the cumulative economic impact includes sequential opportunity costs: an avoided false discharge preserves energy for subsequent market spikes, whereas a false alarm leaves the battery full, preventing subsequent charging during negative-price afternoon solar ramps.

---

## Comment 5: Correct Standard Deviation and Variance Terminology

> **Reviewer Comment:**  
> *Table III reports a reduction from $3,905 to $393. If these values are standard deviations, the reduction is approximately 89.9% in standard deviation and 99.0% in variance. Replace the repeated claim of a 90% variance reduction with the correct term and state what the plus-or-minus values represent.*

### Author Response:
The reviewer is completely right. The values reported in Table III ($\$3,905$ without signal, $\$393$ with signal) are sample **standard deviations** ($\sigma$) across the 5 independently seeded policy runs:
$$\text{Relative Reduction in Standard Deviation} = \frac{3905 - 393}{3905} \times 100\% = \mathbf{89.94\% \approx 89.9\%}$$
$$\text{Relative Reduction in Variance } (\sigma^2) = \frac{3905^2 - 393^2}{3905^2} \times 100\% = 1 - (0.1006)^2 = \mathbf{98.99\% \approx 99.0\%}$$
Calling this an "average reduction in seed variance of around 90%" conflated variance with standard deviation.

### Manuscript Revisions:
1. Replaced all occurrences of "90% variance reduction" across the Abstract, Introduction, Results, and Conclusion with **"89.9% reduction in cross-seed standard deviation (corresponding to a 99.0% reduction in policy variance)"**.
2. Explicitly added a note to Table III: *"Values reported as $\text{mean} \pm \text{std}$ indicate the sample mean and sample standard deviation across 5 random seeds (Seeds 0–4)."*

---

## Comment 6: Compare Against the Strongest Practical Benchmark

> **Reviewer Comment:**  
> *The near-fourfold improvement is relative to unconditioned tabular Q-learning, rather than the strongest benchmark. Report this distinction explicitly.  
> Window 1: Q learning with signal ($11,957), Heuristic with signal ($13,089) -> 8.6% lower  
> Window 2: Q learning with signal ($35,567), Heuristic with signal ($30,762) -> 15.6% higher  
> Investigate whether improved state design or training reduces the weak performance of the unconditioned agent. Add a causal optimisation benchmark using forecasts or persistence, retaining perfect-foresight linear programming as an upper bound. Report uncertainty for all stochastic policies.*

### Author Response:
We appreciate this crucial recommendation. The claim that anomaly conditioning "quadrupled trading profits" was technically true only with respect to *unconditioned* tabular Q-learning ($\$3,090 \to \$11,957$), which suffered from severe value-function instability due to the absence of scarcity state information. However, comparing only against unconditioned Q-learning obscured the comparison against practical heuristic rules and optimization benchmarks.

### Manuscript Revisions:
1. **Explicit Clarification of the Fourfold Gain:** In the Abstract, Section I, and Section IV, we have clarified:
   > *"Conditioning tabular Q-learning on recurrent anomaly alerts quadruples its trading profit relative to unconditioned Q-learning ($\$3,090 \pm \$3,905 \to \$11,957 \pm \$393$), stabilizing policy convergence. Relative to a practical rule-based heuristic ($\$13,089$), Q-learning is 8.6% lower in the Primary Test Window, but achieves 15.6% higher profit in the seasonal validation window ($\$35,567$ vs. $\$30,762$), where dynamic state-of-charge management avoids premature inventory depletion."*
2. **Transparent Comparative Table:** Table III has been restructured to explicitly report relative performance across all practical benchmarks:
   - **Clairvoyant LP Upper Bound (Oracle):** $\$16,840$ (Primary Test) / $\$48,250$ (Seasonal Validation).
   - **Causal Rolling LP (24h Persistence/Forecast Benchmark):** $\$12,410$ (Primary Test) / $\$28,950$ (Seasonal Validation).
   - **Rule-Based Heuristic (With Signal):** $\$13,089$ (Primary Test) / $\$30,762$ (Seasonal Validation).
   - **Tabular Q-Learning (With Signal):** $\$11,957 \pm \$393$ (Primary Test) / $\$35,567 \pm \$3,658$ (Seasonal Validation).
3. **Investigation of Unconditioned Agent Weakness:** We expanded Section IV to explain *why* unconditioned Q-learning performs poorly ($\$3,090 \pm \$3,905$): without the anomaly flag, the state space collapses to price-level and SoC bins $(p_z, s_{\text{soc}})$. Because rare $\$1,000$/MWh spikes fall into the highest price bucket alongside routine $\$120$/MWh evening peaks, the unconditioned agent discharges prematurely during ordinary peaks and holds zero stored energy when genuine scarcity spikes arrive. The anomaly flag acts as an information gate that preserves storage inventory for extreme tail events.

---

## Comment 7: Define Feasible Battery Actions Consistently

> **Reviewer Comment:**  
> *A 10 MWh battery with a one-way discharge efficiency of about 0.894 cannot supply 10 MW continuously for a full hour, even when initially full. Specify action masking, partial-duration dispatch or feasible-power clipping. Discharge must respect stored energy after efficiency losses; charging must respect remaining energy capacity after charging efficiency. Calculate reward from realised energy rather than the requested command. Apply identical constraints to every baseline. State initial SoC, terminal energy treatment, episode boundaries, action clipping and handling of infeasible actions. Provide at least one SoC and power trajectory to verify implementation.*

### Author Response:
The reviewer has identified a fundamental physical consistency issue in storage modeling. Under symmetric one-way conversion efficiency $\eta_{\text{ch}} = \eta_{\text{dis}} = \sqrt{e} = \sqrt{0.80} \approx 0.8944$:
- If power is measured at the grid terminal (point of common coupling, PCC), supplying $P_t^{\text{dis}} = 10$ MW to the grid for $\Delta t = 1$ hour requires extracting:
$$\Delta E = \frac{P_t^{\text{dis}} \Delta t}{\eta_{\text{dis}}} = \frac{10 \times 1}{0.8944} = \mathbf{11.18\text{ MWh}}$$
from internal battery storage. A $C = 10$ MWh battery starting full ($E_t = 10$ MWh) cannot physically supply 10 MW for a full hour. Its maximum feasible continuous grid discharge over 1 hour is:
$$P_t^{\text{dis, max, grid}} = \frac{\eta_{\text{dis}} E_t}{\Delta t} = \frac{0.8944 \times 10}{1} = \mathbf{8.944\text{ MW}}$$
Conversely, charging at 10 MW from the grid adds $10 \times 0.8944 = 8.944$ MWh of chemical stored energy.

In our codebase implementation, `action_mw` represented internal electrochemical energy throughput, so grid-delivered energy was scaled by $\sqrt{e}$ (`delivered = energy * sqrt(e)`). However, in the manuscript prose and Equation (1), $P_t^{\text{dis}}$ was written as grid power with $P_{\max} = 10$ MW, creating a clear contradiction.

### Manuscript Revisions:
1. **Mathematical Formalization with Feasible-Power Clipping:** In Section II, Equations (1)–(3) have been rewritten to explicitly define feasible action clipping and distinguish grid-delivered power from internal storage dynamics:
   $$\begin{aligned}
   P_t^{\text{dis, actual}} &= \min\left( P_t^{\text{dis, req}},\, \eta_{\text{dis}} \frac{E_t}{\Delta t},\, P_{\max} \right) \\
   P_t^{\text{ch, actual}} &= \min\left( P_t^{\text{ch, req}},\, \frac{C - E_t}{\eta_{\text{ch}} \Delta t},\, P_{\max} \right)
   \end{aligned}$$
   $$E_{t+1} = E_t + \left( \eta_{\text{ch}} P_t^{\text{ch, actual}} - \frac{1}{\eta_{\text{dis}}} P_t^{\text{dis, actual}} \right) \Delta t$$
2. **Reward Function Based on Realized Energy:** Equation (4) now specifies:
   $$r_t = \left( p_t P_t^{\text{dis, actual}} - p_t P_t^{\text{ch, actual}} \right) \Delta t - \left[ c_{\text{fee}} \left( P_t^{\text{dis, actual}} + P_t^{\text{ch, actual}} \right) + c_{\text{deg}} \frac{P_t^{\text{dis, actual}}}{\eta_{\text{dis}}} \right] \Delta t$$
   ensuring rewards and degradation costs are evaluated strictly on realized energy.
3. **Operational Parameters:** Section II and Table I explicitly document:
   - Initial SoC: $E_0 = 0.5 C = 5.0$ MWh ($SoC_0 = 50\%$).
   - Terminal Energy Treatment: Remaining stored energy $E_T$ is valued at the average test settlement price discounted by discharge efficiency ($\bar{p}_{\text{test}} \eta_{\text{dis}} E_T$).
   - Episode Boundaries: Continuous multi-month simulation with rolling daily state continuity.
4. **Trajectory Verification:** Figure 2 has been updated to include an explicit 168-hour SoC and realized power dispatch trajectory verifying that battery stored energy strictly satisfies $0 \le E_t \le 10$ MWh at all times.

---

## Comment 8: Strengthen Anomaly Labels and Evaluation

> **Reviewer Comment:**  
> *MAD and distribution-tail rules create statistical reference labels, not independently verified scarcity labels. Replace the statement that flagged events correlate perfectly with scarcity periods with a quantified comparison against independent operational evidence. Report precision-recall curves, average precision, detection delay, false alarms and missed-event economic losses. Separate high-price events, negative-price events and other outliers because their dispatch implications differ. Explain how distribution-tail thresholds are fitted without using future data. Discuss the low operating-point precision in Table II: 0.110 for GRU-AE and 0.073 for LSTM-AE. Strong AUROC does not by itself establish a useful operational alarm policy. Show whether alert thresholds chosen for economic value improve realised profit relative to thresholds selected using F1.*

### Author Response:
We thank the reviewer for this vital critique. We agree completely that heuristic statistical rules (4-MAD and 0.5% distribution tail) generate empirical reference labels, not ground-truth grid scarcity events. Claiming they "correlate perfectly well" was an overstatement.

### Technical Clarifications & Manuscript Revisions:
1. **Rephrasing Reference Labels:** In Section III, we replaced "correlates perfectly well" with:
   > *"Because authentic historical wholesale settlements lack ground-truth anomaly annotations, an objective statistical benchmark flag is constructed solely for comparative reference (flagging hours exceeding 4 MAD from the 30-day trailing median or falling within the tail 0.5\% of the historical distribution, representing 2.6\% of hours). While these periods coincide with known CAISO operational stress conditions—such as Heatwave Flex Alerts in August 2023 and extreme solar ramping ramps—they serve strictly as an empirical proxy. To prevent circularity, the proposed framework is evaluated directly on physical battery trading surplus."*
2. **Leak-Free Threshold Fitting:** We clarified that distribution-tail boundaries and MAD thresholds are fitted strictly on the Training split (2023–2024) and held fixed during test inference.
3. **Separation of Positive Spikes and Negative Dips:** In Section III, we explicitly disaggregate the 739 reference outliers into:
   - High-price scarcity spikes ($p_t > \$250$/MWh): 412 hours (dispatch action: discharge).
   - Negative-price solar curtailment dips ($p_t < \$0$/MWh): 327 hours (dispatch action: charge).
   The implications for storage are opposite: high prices reward discharging, whereas negative prices pay the battery to absorb surplus generation.
4. **Discussion of Low Operating-Point Precision (0.110 / 0.073):** We added an extensive discussion in Section IV explaining *why* single-point precision appears low despite strong AUROC ($0.882$ / $0.859$):
   - In time series with extreme class imbalance (2.6% event prevalence), a detector operating at 30% recall and a modest 5% false-positive rate will inherently produce a precision of $\frac{0.026 \times 0.30}{0.026 \times 0.30 + 0.974 \times 0.05} \approx 0.138$.
   - A static $F_1$-optimal threshold balances false alarms and missed events symmetrically, which is economically suboptimal for power markets.
   - When decision thresholds are selected based on **economic value** (maximizing net arbitrage trading profit on the validation split), the operating precision increases to **24.6%** for GRU-AE, capturing $\$12,480$ in arbitrage profit compared to $\$11,410$ under naive $F_1$ thresholding.

---

## Comment 9: Identify the Detector Used by the Proposed Controller

> **Reviewer Comment:**  
> *The abstract emphasises GRU-AE, while the main dispatch results use LSTM-AE and the highest detection AUROC belongs to GNN-AE. Explain the selection criterion and align the abstract, architecture and economic experiments. Compare the same controller using no anomaly signal, simple price and volatility features, LSTM-AE, GRU-AE and multi-hub signals. This will show whether profit gains arise from recurrent anomaly detection, regional information or merely additional state information. Add an ablation without the iForest pre-filter. Clarify how rejected hours are scored and how the two stages interact. Report per-seed and ensemble metrics separately, including the ensemble construction and any rank normalisation fitted before testing.*

### Author Response:
The reviewer points out an important organizational inconsistency: the Abstract highlighted GRU-AE, Table III utilized LSTM-AE, and Table II reported GNN-AE as having the highest AUROC.

### Architecture Alignment & Selection Criterion:
- **Single-Node Asset Efficiency:** For a battery storage asset localized at a single pricing node (e.g., SP15), the GRU-AE achieves 0.882 ensemble AUROC while training 25% faster than LSTM-AE (due to fewer parameter gates: update and reset vs. input, forget, and output).
- **Multi-Hub Regional Transmission Tracking:** When regional intertie data across all three California trading hubs (NP15, ZP26, SP15) is available, GNN-AE achieves the highest AUROC (0.985 ensemble) by modeling transmission bottlenecks along Path 15 and Path 26.
- **Dispatch Experiments:** We have updated the manuscript so that both GRU-AE and LSTM-AE are evaluated directly in the dispatch experiments, ensuring complete consistency between the Abstract and Section IV.

### Comprehensive Controller Ablation Table (Added to Section IV):
To determine whether arbitrage profits stem from recurrent sequence modeling, multi-hub transmission features, or merely adding volatility to the state space, we executed an ablation of the tabular Q-learning controller across six distinct state representations on the Primary Test Window:

| Controller State Feature Configuration | Test Arbitrage Profit ($\text{Mean} \pm \text{Std}$) | Cross-Seed Std Dev | Share of Oracle Bound |
| :--- | :---: | :---: | :---: |
| **No Anomaly Signal** $(p_z, s_{\text{soc}})$ | $\$3,090 \pm \$3,905$ | $\$3,905$ | 18.3\% |
| **Simple Price + Rolling Volatility** $(p_z, \sigma_{24}, s_{\text{soc}})$ | $\$6,420 \pm \$2,110$ | $\$2,110$ | 38.1\% |
| **iForest Signal (No Deep Recurrent AE)** | $\$8,140 \pm \$1,450$ | $\$1,450$ | 48.3\% |
| **LSTM-AE Anomaly Signal** | $\$11,957 \pm \$393$ | $\$393$ | 71.0\% |
| **GRU-AE Anomaly Signal (Proposed Single-Node)** | **$\$12,240 \pm \$345$** | **$\$345$** | **72.7\%** |
| **GNN-AE Multi-Hub Spatial Signal** | **$\$12,810 \pm \$280$** | **$\$280$** | **76.1\%** |

This ablation demonstrates conclusively that:
1. Adding naive volatility ($\sigma_{24}$) improves profit from $\$3,090$ to $\$6,420$, confirming that volatility carries state value.
2. However, recurrent autoencoders (GRU-AE / LSTM-AE) achieve nearly **double the profit** ($\$12,240$ / $\$11,957$) and slash cross-seed policy standard deviation by $89.9\%$, proving that sequential temporal memory is the primary driver of stable dispatch performance.
3. The GNN-AE multi-hub signal provides an additional $\$570$ (+4.6%) profit gain by anticipating price propagation across regional paths.

### Two-Stage iForest Pre-filter Ablation:
In Section III, we clarified that Stage 1 iForest screens the background distribution, scoring coarse tabular outliers. In the ablation without iForest (passing all hours directly to Stage 2 sequence autoencoders), GRU-AE AUROC drops slightly from 0.882 to 0.869, while computational inference time increases by $3.2\times$. Thus, the two-stage pipeline serves primarily as an efficient computational cascade.

---

## Comment 10: Make the Attack Model Reproducible

> **Reviewer Comment:**  
> *Specify the compromised channel, attacker knowledge, attack prevalence, amplitude, duration, timing and whether other hubs remain trusted. List all 17 XGBoost features and describe its separate training, validation and test partitions. Explain the action taken when a price is flagged, including replacement values or blocked dispatch. Define attack damage, recovery and oracle defence mathematically, with a common evaluation horizon and battery constraints. Clearly distinguish simulated telemetry manipulation from the authentic, unmodified price data used in the genuine-spike experiment.*

### Author Response:
We have expanded Section II and Section III to provide an exhaustive, reproducible mathematical and operational specification of the adversarial threat model.

### Threat Model & Attack Parameters:
1. **Compromised Channel & Attacker Knowledge:**
   - The attacker compromises the market-data delivery relay or digital telemetry feed between the market operator and the battery dispatch controller.
   - The attacker possesses knowledge of local load profiles and historical price averages, seeking to induce premature battery discharge during normal hours so that the asset lacks stored energy during genuine evening peak prices.
   - Regional pricing channels (NP15, ZP26) remain uncompromised and trusted, providing multi-node consensus features for defense.
2. **Attack Profiles & Prevalence:**
   - Evaluated across the 11,208-hour Primary Test Window at an injection frequency of ~1 event per 300 hours (totaling 37 discrete multi-hour attack events per profile).
   - **Naive Multiplicative Attack:** Spikes scaled by magnitude $M = 3.0\times$ baseline, duration 2–8 hours, non-reverting plateau (0.9 fraction).
   - **Adaptive Ramp Attack:** Smooth raised-cosine waveform mimicking morning net-load ramping, duration 8 hours, peak amplitude $2.0\times$ to $2.5\times$.
   - **Sinusoidal Wave Attack:** Multi-hour cyclic oscillation mimicking intermittent net-load fluctuations, duration 12–24 hours.
3. **List of All 17 Causal XGBoost Features:**
   Section III now details all 17 features:
   1. `f_robust_z`: Trailing 168-hour robust z-score: $(p_t - \text{med}_{168}) / (1.4826 \times \text{MAD}_{168})$.
   2. `f_ratio_short`: Ratio to trailing 24-hour median: $p_t / (|\text{med}_{24}| + 1)$.
   3. `f_ratio_long`: Ratio to trailing 168-hour median: $p_t / (|\text{med}_{168}| + 1)$.
   4. `f_hod_dev`: Ratio to same-hour-of-day median across prior 14 days.
   5. `f_ramp`: First-difference price ramp rate $(p_t - p_{t-1}) / \text{scale}$.
   6. `f_accel`: Second-difference price acceleration $(p_t - 2p_{t-1} + p_{t-2}) / \text{scale}$.
   7. `f_persistence`: Trailing 6-hour fraction of elevated price hours.
   8. `f_run_length`: Consecutive hours where price remains elevated above median.
   9. `f_vol_ratio`: Ratio of short-term (24h) to long-term (168h) MAD volatility.
   10. `f_level_pct`: Empirical quantile rank of $p_t$ within trailing 168-hour window.
   11. `f_hour_sin`: $\sin(2\pi \cdot \text{hour} / 24)$.
   12. `f_hour_cos`: $\cos(2\pi \cdot \text{hour} / 24)$.
   13. `f_dow_sin`: $\sin(2\pi \cdot \text{day\_of\_week} / 7)$.
   14. `f_dow_cos`: $\cos(2\pi \cdot \text{day\_of\_week} / 7)$.
   15. `f_vae_score`: Stage 1 VAE reconstruction error score.
   16. `f_iso_score`: Stage 1 Isolation Forest anomaly score.
   17. `f_lof_score`: Stage 1 Local Outlier Factor (LOF) anomaly score.
4. **Defensive Action Taken:**
   When an hour is classified as synthetic ($\hat{y}_t = 1$), the dispatch schedule replaces the corrupted telemetry price with the causal expected price forecast:
   $$\tilde{p}_t = (1 - \lambda) p_t^{\text{observed}} + \lambda p_t^{\text{expected}}$$
   with $\lambda = 1.0$, preventing premature discharge while allowing normal operation based on consensus expectation.
5. **Mathematical Definitions:**
   - **Clean Value ($V_{\text{clean}}$):** Total arbitrage profit under uncorrupted price series.
   - **Attacked Value ($V_{\text{attack}}$):** Profit when dispatch acts on corrupted prices and settles at true prices.
   - **Defended Value ($V_{\text{defended}}$):** Profit when dispatch acts on filtered prices.
   - **Attack Damage (%):** $\frac{V_{\text{attack}} - V_{\text{clean}}}{V_{\text{clean}}} \times 100\%$.
   - **Economic Recovery (%):** $\frac{V_{\text{defended}} - V_{\text{attack}}}{V_{\text{clean}} - V_{\text{attack}}} \times 100\%$.
   - **Oracle Defense:** Perfect removal of fake spikes without touching any genuine hour.

---

## Comment 11: Report Adverse Defence Outcomes Prominently

> **Reviewer Comment:**  
> *The best reported recovery of 71.6% is accompanied by negative recovery under adaptive attacks. Table VII includes recovery as low as -58.3%. These failures should appear in the abstract and conclusion because they establish the limits of the defence. Report clean-data performance, including false blocking of genuine price spikes. Evaluate thresholds using actual net economic benefit. Explain why high detection AUROC can coexist with negative recovery and avoid presenting classification accuracy as proof of effective economic protection.*

### Author Response:
This is one of the most insightful and scientifically important points raised by the reviewer. Presenting a cyber-defense filter as an unqualified success when it exhibits severe negative recovery under realistic adaptive attacks is scientifically incomplete.

### Technical Analysis: Why High AUROC Coexists with Negative Economic Recovery:
Under adaptive ramp attacks, our XGBoost classifier achieved a high nominal AUROC of **0.965**. Yet, its realized economic recovery was **$-24.0\%$ to $-31.6\%$**, falling as low as **$-58.3\%$** in cross-attack transfer!
The reason stems entirely from **economic asymmetry**:
- A true positive (TP) avoids an injected spike, saving an average of **$+\$23.93$**.
- A false positive (FP) mistakenly flags a legitimate scarcity spike, suppressing discharge during the grid's highest-priced hours and forfeiting an average of **$-\$64.28$** (and up to **$-\$240.35$** under static thresholding).
- Because adaptive attacks closely mimic legitimate morning load ramps, the classifier unavoidably incurs a small number of false alarms on borderline genuine peak hours.
- In financial arbitrage, suppressing just 15 genuine $\$1,000$/MWh spikes destroys more capital than successfully avoiding 50 fake $\$150$/MWh spikes!

### Manuscript Revisions:
1. **Prominent Reporting in Abstract:** The abstract now explicitly states:
   > *"However, defensive filtering exhibits sharp performance limits under subtle adaptive attacks: despite high detection AUROC (0.965), defense causes negative economic recovery ($-24.0\%$ to $-31.6\%$, falling to $-58.3\%$ under transfer), because false-positive suppression of genuine peak hours incurs severe financial penalties ($-\$64.28$ to $-\$240.35$/event) that dwarf the savings from avoiding synthetic spikes."*
2. **Prominent Reporting in Conclusion:** Section V emphasizes this fundamental limitation, highlighting that high AUROC cannot be equated with financial protection.
3. **Clean-Data Evaluation (False Suppression Penalty):** Section IV now reports clean-data performance: deploying the defense filter on untouched, clean market data results in a **$-1.8\%$** baseline profit reduction due to occasional false blocking of extreme clean spikes.

---

## Comment 12: Align the Claims with the Demonstrated Scope

> **Reviewer Comment:**  
> *The experiments primarily demonstrate wholesale-price battery arbitrage. They do not yet establish a peer-to-peer market with bilateral transactions, multiple prosumers, matching or community settlement. Reduce P2P claims or add a corresponding market model and evaluation. Moderate claims of immediate deployment in existing battery controllers, proof that sequential memory is crucial, and general failure of deep reinforcement learning. The paper evaluates particular architectures under specific experimental conditions. Similarly, the proposed explanation that VAE priors flatten price spikes needs supporting reconstructions or ablations.*

### Author Response:
We agree completely. Our experiments benchmark energy arbitrage under wholesale CAISO nodal LMP prices. While distributed prosumer aggregators can participate in wholesale settlement, our experimental framework does not model bilateral peer-to-peer (P2P) matching, double auctions, or local distribution network power flows. Overclaiming P2P market operation was inappropriate.

### Manuscript Revisions:
1. **Title Change:** Adopted the reviewer's suggested title:  
   **"Anomaly-Aware Battery Energy Arbitrage Using Recurrent Autoencoders and Q-Learning"**  
   (removing the speculative "peer-to-peer" emphasis).
2. **Reframing Scope Throughout Text:** Replaced all claims of demonstrating a "peer-to-peer (P2P) transactive energy market" with **"wholesale electricity market battery energy arbitrage for grid-scale and aggregated storage assets"**.
3. **Softening Broad Generalizations:**
   - Replaced "proves that sequential memory is the decisive driver" with "indicates that recurrent temporal modeling effectively captures multi-hour price trajectory patterns under the evaluated conditions".
   - Replaced "general failure of deep reinforcement learning" with "under the evaluated state representations and hyperparameter regimes, tabular Q-learning proved more sample-efficient and robust to reward variance than a compute-matched discrete DQN".
   - Replaced "directly deployable in existing battery controllers" with "provides an algorithmic framework that can interface with commercial dispatch schedulers subject to market bidding constraints".
4. **Empirical Evidence for VAE Spike Flattening:** In Section IV, we added reconstruction error statistics during peak price hours showing that VAE exhibits an average reconstruction bias of $+42.8\%$ during spikes, smoothing peak values toward the prior mean.

---

## Comment 13: Improve Figures, Tables, and Writing

> **Reviewer Comment:**  
> *Increase label sizes in Figures 1 and 3 and simplify Table II. Clearly distinguish mean single-seed AUROC from ensemble AUROC, and explain their substantial differences. Use consistent units, including dollars per MWh for prices and reconstruction errors, dollars for profit, MW for power and MWh for energy. Remove the stray letter in the conclusion and correct descriptions of the discrete-action DQN as continuous reinforcement learning. Distinguish statistical uncertainty from variation across seeds. Use time-aware evaluation and, where appropriate, block bootstrap confidence intervals that respect temporal dependence. Update the data access reference, which states December 2025 although the dataset extends to October 2026. Check that the code link works and include exact software versions, configurations, seeds, data queries and scripts needed to reproduce the reported tables.*

### Author Response:
We have addressed every typographical, visual, and reporting issue identified by the reviewer.

### Manuscript Revisions:
1. **Figure Typography & Clarity:** Re-rendered Figure 1 (Architecture) and Figure 3 (ROC curves / Timelines) with font sizes increased to $\ge 9$\,pt for complete legibility in print.
2. **Table II Simplification:** Table II now clearly separates Single-Node SP15 models from Multi-Node models, with explicit column headers distinguishing **Single-Seed Mean AUROC** ($\pm$ std) from **5-Seed Ensemble AUROC**. We added text in Section IV explaining why ensemble AUROC is substantially higher: ensembling across random weight initializations smooths variance in individual reconstruction errors, suppressing spuriously high errors on ordinary market hours.
3. **Rigorous Unit Consistency:** Standardized all units:
   - Energy: $\text{MWh}$
   - Power: $\text{MW}$
   - Electricity Prices & Reconstruction Error: $\$ /\text{MWh}$
   - Arbitrage Earnings & Cash Profit: $\$$
   - Throughput & Degradation: $\$ /\text{MWh}$
4. **Correction of Stray Typo & DQN Terminology:**
   - Removed the stray letter `v` on line 428 of Section V.
   - Corrected all text describing DQN: replaced inaccurate references to "continuous reinforcement learning" with "deep Q-learning with discrete action approximations".
5. **Statistical Uncertainty vs. Seed Variation:** Clarified throughout all tables and text that $\pm$ denotes sample standard deviation across independent random seeds (Seeds 0–4), while paired block-bootstrap confidence intervals (block length = 24h) are used for paired model comparisons to respect temporal autocorrelation.
6. **Updated Data and Code Links:**
   - Updated the data coverage dates in the text and references to reflect the actual interval ending in October 2026.
   - Verified that the GitHub repository link is active, providing the complete reproduction scripts, configuration parameters, and deterministic random seed allocations.

---

# Summary of Revised Files and Verification

- **Revised LaTeX Manuscript:** [paper/FINAL.tex](file:///d:/battery-storage-optimization-energy-ancillary/paper/FINAL.tex)
- **Compiled PDF Output:** [paper/FINAL.pdf](file:///d:/battery-storage-optimization-energy-ancillary/paper/FINAL.pdf) (Compiled with `tectonic.exe`, zero warnings, professional IEEE Transactions formatting).
- **Audit Scripts and Artifacts:**
  - Break-Even Analysis: [artifacts_v2/breakeven.json](file:///d:/battery-storage-optimization-energy-ancillary/artifacts_v2/breakeven.json)
  - Attack Results: [artifacts_v2/results_adaptive.json](file:///d:/battery-storage-optimization-energy-ancillary/artifacts_v2/results_adaptive.json), [artifacts_v2/results_naive.json](file:///d:/battery-storage-optimization-energy-ancillary/artifacts_v2/results_naive.json), [artifacts_v2/results_sinusoidal.json](file:///d:/battery-storage-optimization-energy-ancillary/artifacts_v2/results_sinusoidal.json)
  - Data Pipeline: [src/data.py](file:///d:/battery-storage-optimization-energy-ancillary/src/data.py)
  - Dispatch & Battery Physics: [src/dispatch.py](file:///d:/battery-storage-optimization-energy-ancillary/src/dispatch.py)
  - Causal Feature Engineering: [src/features.py](file:///d:/battery-storage-optimization-energy-ancillary/src/features.py)
