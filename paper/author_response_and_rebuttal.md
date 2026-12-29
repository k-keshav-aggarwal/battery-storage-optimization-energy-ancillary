# Author Response and Revision Summary

**Manuscript:** *Anomaly-Aware Battery Energy Arbitrage Using Recurrent Autoencoders and Q-Learning*  
**Authors:** Keshav Aggarwal, Mukesh Singh, Ashima Singh, Wayes Tushar, and Arnab Bhattacharjee  
**Target Venue:** *IEEE Transactions on Smart Grid / IEEE Transactions on Sustainable Energy*  
**Files:** [`paper/FINAL.tex`](FINAL.tex), [`paper/FINAL.pdf`](FINAL.pdf), [`artifacts_v3/clean_results.json`](../artifacts_v3/clean_results.json), [`artifacts_v3/adv_results.json`](../artifacts_v3/adv_results.json)

---

## 1. Summary of Revisions for the Latest Review ([`reviews/Review_2_Final_Manuscript.md`](../reviews/Review_2_Final_Manuscript.md))

We addressed every priority revision, wording edit, terminology rule, and figure/table suggestion in the 9-page compiled manuscript ([`FINAL.pdf`](FINAL.pdf)):

1. **Separated the three roles early (pp. 1–3, Fig. 1):**  
   The Abstract, Section I (before the contribution list), Section III-A, and **Fig. 1** (`architecture.png`) now use the same plain labels: **XGBoost** screens and corrects incoming price telemetry before dispatch, the **five-seed GRU-AE ensemble** scores unusual 24-hour market patterns, and **tabular Q-learning** dispatches the 10 MW / 10 MWh battery using that state.
2. **Named the baseline and revenue scope beside every headline percentage:**  
   - **+75.1% energy-only profit gain:** explicitly tied to unconditioned tabular Q-learning (`$6,930` to `$12,135 ± $450`, `+$5,205`; Welch's *t* = 4.34, *p* = 0.0108), while noting right alongside that Clairvoyant LP (`$50,954`), 24-hour Rolling LP (`$48,135`), the static quantile heuristic (`$18,130`), Q+iForest (`$16,609 ± $1,730`), and Q+LSTM-AE (`$12,439 ± $1,081`) earn more in energy-only arbitrage (Table II).
   - **+17.0% reserve co-optimization gain:** explicitly tied to the co-optimized quantile heuristic (`$322,137 ± $6,266` vs. `$275,280`, `+$46,857`) with `24.9%` fewer EFCs (`89.7` vs. `119.4`). Compared with unconditioned co-optimized Q-learning (`$323,502 ± $12,755`), Q+GRU-AE matches mean revenue while cutting cross-seed SD by `50.9%` (`75.9%` lower variance).
3. **Qualified "100.0% precision" on first use and split event polarity:**  
   Removed "ensemble classifier" from the Abstract (now *"five-seed GRU-AE anomaly detector ensemble"*). Qualified `100.0%` precision on first use as measured **against the 234 statistical proxy labels** (`3.76%` of the `6,216 h` Primary Test Window), with exact budget and alert counts: **`32` alerts at a `0.5%` validation flag budget** (`13.7%` recall, `0.978` AUROC, `0.731` AP) and **`19` alerts at the `0.3%` profit-recalibrated budget**. Checking polarity shows `29/32` alerts at `0.5%` (`18/19` at `0.3%`) are negative-price hours and `3/32` are positive peaks (`$107.43/MWh` Aug. 22, 2025; `$88.02` and `$102.22/MWh` Jan. 26, 2026); tested separately against normal hours, GRU-AE scores `0.999` AUROC on negative flags and `0.959` on positive flags.
4. **Restructured Results, tightened Discussion, and kept Conclusion focused:**  
   Section V now runs cleanly through **V-A Detector Benchmarking**, **V-B Energy-Only Arbitrage and Cycling Performance**, **V-C Ancillary Reserve Co-Optimization**, and **V-D Telemetry Defense, Break-Even Precision, and Cross-Attack Transfer**. Section VI explains trade-offs without rehashing headline tables, and Section VII leads with the core finding and the cross-attack transfer limitation.
5. **Grammar, terminology, figures, tables, and layout:**  
   Applied all 8 requested wording edits; standardized `Primary Test Window`, `Rolling LP`, `break-even`, and `24 h` vs. `24-hour`; reordered **Fig. 1** before **Fig. 2**; updated axis labels, line styles, insets, event strips, aligned PnL/win-rate panels, operating-point notes, diverging colorbars, and caption direction across **Figs. 1–7**; separated columns and expanded notes in **Tables II, III, IV, and VI**. Trimmed stiff phrasing and fit the entire paper cleanly onto **9 balanced pages** (`0` overfull hboxes, `0` undefined refs/citations).

---

## 2. Responses to the 13-Point Technical Review ([`reviews/Paper_Review_and_Recommendations.docx`](../reviews/Paper_Review_and_Recommendations.docx))

1. **Market decision and settlement timeline:** Sections I and IV-A distinguish hourly CAISO DAM schedules from 15-minute FMM and 5-minute RTD settlements. Latency claims cover compute time only (`0.055 ms/h` feature extraction; `4.96 ms` per 24-hour GRU-AE block, or `24.8 ms` for 5 seeds, `<0.0083%` of a 5-minute RTD interval). *Still optional for future work:* adding an explicit market-timing clock diagram.
2. **Validation vs. independent testing:** Table I lists exact non-overlapping dates, counts, and permitted uses (`Training`: Jan. 12, 2023–Dec. 31, 2024; `Validation`: Jan. 1–Jun. 30, 2025; `Primary Test Window`: Jul. 1, 2025–Mar. 16, 2026). All scalers, CDF ranks, Q-tables, and thresholds stay inside Training/Validation (`tests/test_pipeline.py` enforces zero leakage, 10/10 passing).
3. **Dataset counts, outage truncation, and hub naming:** Documented the `4,464 h` outage (`Mar. 17–Sep. 19, 2026`) and clean truncation at `Mar. 16, 2026 (23:00 PT)`, giving `27,840 h` (`27,740` observed, `99.64%` completeness). Also clarified explicitly in Section IV-B that the univariate target series (labeled `SP15` in figures and code) is the **hourly three-hub mean** across `NP15`, `SP15`, and `ZP26` (`r = 0.980`, MAE `$3.22/MWh` vs. standalone `SP15`), while individual hub series feed `MV-LSTM` and `GNN-AE`.
4. **Break-even precision (`p*`) and marginal coupling:** Equation (18), Section V-D, and Table V explain why the run-level average (`p* = 0.513 ± 0.203` across `13` valid runs out of `15`; Naive seed 1 has zero FPs, Adaptive seed 0 yields `+$1.49/h` per FP) differs from `16.41/(16.41 + 19.58) = 0.456` on column averages. Section V-D now also states directly that TP and FP subsets are evaluated separately against the attacked baseline, measuring average marginal value per flagged hour rather than strictly additive event values under coupled SoC constraints.

| Attack | Seed | Operating Prec. *p* | Saved / TP (`$/h`) | Lost / FP (`$/h`) | Run Break-Even *p*\* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive | 0 | 0.974 | +$17.73 | -$33.80 | 0.656 |
| Naive | 1 | 0.965 | +$19.80 | $0.00 *(no FP)* | — |
| Naive | 2 | 0.851 | +$16.19 | -$35.84 | 0.689 |
| Naive | 3 | 0.908 | +$22.60 | -$7.50 | 0.249 |
| Naive | 4 | 0.913 | +$18.64 | -$13.80 | 0.425 |
| Adaptive | 0 | 0.948 | +$12.18 | +$1.49 | — |
| Adaptive | 1 | 0.933 | +$9.51 | -$12.80 | 0.574 |
| Adaptive | 2 | 0.895 | +$4.32 | -$20.50 | 0.826 |
| Adaptive | 3 | 0.757 | +$1.97 | -$6.11 | 0.756 |
| Adaptive | 4 | 0.800 | +$10.20 | -$30.85 | 0.751 |
| Sinusoidal | 0 | 0.744 | +$37.83 | -$16.39 | 0.302 |
| Sinusoidal | 1 | 0.701 | +$28.68 | -$15.17 | 0.346 |
| Sinusoidal | 2 | 0.676 | +$29.52 | -$13.72 | 0.317 |
| Sinusoidal | 3 | 0.756 | +$32.34 | -$16.66 | 0.340 |
| Sinusoidal | 4 | 0.738 | +$32.13 | -$24.47 | 0.432 |
| **Aggregate Mean** | **0–4** | **0.837** | **+$19.58** | **-$16.41** | **0.513 ± 0.203** |

5. **SD vs. variance terminology:** Fixed the remaining error in Section VI-B (previously said *"halving the seed-to-seed variance"*). Every spread claim now reports cross-seed **SD** accurately (`-83.0%` SD energy-only: `$2,645` to `$450`; `-50.9%` SD co-optimized: `$12,755` to `$6,266`, which is `75.9%` lower variance).
6. **Practical benchmarks:** Table II includes Clairvoyant LP (`$50,954`), 24-hour Causal Rolling LP (`$48,135`), static quantile heuristic (`$18,130`), and 6 RL state tuples plus DQN, reporting uncertainty for every stochastic run.
7. **Feasible battery physics:** Equations (1)–(4) enforce converter power clipping and SoC bounds with `eta = sqrt(0.80)`, `10 MW / 10 MWh`, `E0 = 5.0 MWh`, terminal valuation, and realized-energy rewards across all controllers. Verified visually in **Fig. 2** and programmatically by unit tests.
8. **Anomaly labels and polarity:** Qualified all flags as 30-day rolling robust-*z* statistical proxy labels (`0` test hours exceed training `[0.5th, 99.5th]` quantiles `-$27.86` to `$202.06/MWh`). Reported AP (`0.731` GRU-AE, `0.747` LSTM-AE), profit-based budget recalibration (`0.3%`, `19` alerts), and the **positive- vs. negative-price breakdown** (`121` positive / `113` negative flags; `29/32` alerts negative; separate AUROC `0.959` positive vs. `0.999` negative; `55/121` positive and `113/113` negative caught at `5.0%` budget). *Remaining open if requested by journal:* independent CAISO operational alerts (Flex Alert/EEA), PR-curve plot, and detection-delay metric.
9. **Consistent detector selection & ablations:** Aligned GRU-AE throughout the Abstract, Fig. 1, Method, Table II, and Results; reported single-seed mean ± SD alongside 5-seed ensemble AUROC and AP for all 7 detectors.
10. **Attack model & XGBoost reproducibility:** Updated Section IV-C and IV-D directly from `src/classify.py` and `src/attack.py` — listing all 17 causal features, XGBoost hyperparameters (`300` trees, depth `4`, `lr = 0.05`, subsample/colsample `0.9`, `scale_pos_weight`), train/val/test split, exact attack parameters (`20` events per seed, Naive 2–8 h plateau/reverting, Adaptive 6–10 h raised cosine, Sinusoidal 7–11 h 1.5–2.5 cycles, `2.4–3.3×`), and exact seed-0 / 5-seed hour counts (`125 / 182 / 195 h`; means `116.6 / 181.8 / 198.8 h`). Also removed the inaccurate claim that clean `NP15`/`ZP26` were fed alongside corrupted `SP15`.
11. **Negative transfer, clean overhead, and recovery SDs:** Reported `0.0% ± 0.0%` clean overhead and `-25.9%` / `-17.3%` / `-23.9%` negative LP recovery prominently across Abstract, Table VI, Fig. 7, Discussion, and Conclusion. Added the missing **Naive (`±97.8%`)** and **Adaptive (`±226.0%`)** SDs to `Q Rec. Con. (%)` in Table IV and explained why tiny denominators (`-0.69%` and `-0.03%` damage) inflate those percentages.
12. **Scope alignment & VAE evidence:** Removed P2P/microgrid overclaims, framed results around wholesale CAISO arbitrage and reserve co-optimization, and backed the VAE oversmoothing explanation with RMSE (`$30.29` vs. `$19.48/MWh`) and spike underestimation (`+10.7%` vs. `+49.2%`).
13. **Typography, units, and build hygiene:** Consistent `MW`, `MWh`, `$/MWh`, `$`, `h`, exact cutoff and versions (`Intel Core i7-1355U`, `16 GB RAM`, `PyTorch 2.4`, `XGBoost 2.0`, `SciPy HiGHS`), **9 balanced pages**, `0` overfull hboxes, `0` undefined refs/cites. *Optional for journal:* block bootstrap CIs on hourly series.

---

## 3. Prose Polish ([`reviews/Revieewww.txt`](../reviews/Revieewww.txt))

Adopted the 4-contribution structure with current `artifacts_v3` figures (`$6,930 → $12,135`, `-83.0%` SD, `-24.0%` EFCs), American English, IEEE `Fig.`/`(eq)` citations, and replaced stiff/overly dramatic wording (e.g., `"drastically transformed"`, `"conflating"`, `"markedly"`, `"serves as"`, `"Notably,"`, `"underscoring the need"`).
