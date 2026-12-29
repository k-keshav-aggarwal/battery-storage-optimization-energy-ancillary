# Manuscript Review — Anomaly-Aware Battery Energy Arbitrage Using Recurrent Autoencoders and Q-Learning

> **Saved:** 2026-12-28 (verbatim copy preserved prior to professor meeting)  
> **Target manuscript:** `paper/FINAL.tex` / `paper/FINAL.pdf`  
> **Derived checklist:** [`../paper/revision_checklist.md`](../paper/revision_checklist.md)  
> **Author rebuttal:** [`../paper/author_response_and_rebuttal.md`](../paper/author_response_and_rebuttal.md)

---

## Priority revisions

1. **Clarify the two detection tasks (pp. 1–3).** Explain early that XGBoost screens incoming price telemetry, the GRU autoencoder scores unusual market patterns, and Q-learning uses the resulting information to dispatch the battery. Place this explanation before the contribution list and use the same terms in Figure 1.
2. **Name the baseline beside each headline result (pp. 1, 6–9).** The 75.1% increase is relative to unconditioned Q-learning for energy-only arbitrage. The 17.0% increase is relative to the quantile heuristic when reserve services are included. Table II shows higher energy-only profits for several other strategies. State the comparator and revenue scope alongside each percentage.
3. **Qualify "100.0% precision" on first use (pp. 1, 5–6, 9).** The abstract calls the GRU-AE an "ensemble classifier," which readers may confuse with the XGBoost telemetry classifier. State that the GRU-AE achieved 100% precision against the statistical proxy labels at the reported operating point. Give the corresponding alert count and flag budget in the results.
4. **Restructure the results and trim repetition (pp. 5–9).** Give detector benchmarking its own subsection, followed by energy-only results, reserve results, and telemetry defense. Use the discussion to explain trade-offs. In the conclusion, state the main finding and the limitation on transfer between attack scenarios.

## Grammar and wording

| Location | Current wording | Suggested revision |
|---|---|---|
| Abstract, p. 1 | "ensure that the stored energy lasts during scarce scenarios" | "preserve stored energy for periods of electricity scarcity" |
| Abstract, p. 1 | "pre-execution sanitation of feeds using a calibration of an economical classifier" | "screening and correction of price telemetry before dispatch using a calibrated classifier" |
| Introduction, p. 1 | "drives down locational marginal prices (LMPs) into the zone of negativity" | "can drive locational marginal prices (LMPs) below zero" |
| Contribution 2, p. 1 | "more profitable by \$12,135 (\$6,930 to \$12,135; +75.1%)" | "increased test profit from \$6,930 to \$12,135, a gain of \$5,205 (75.1%)" |
| Section III-B, p. 3 | "Operational variables assess a power plant with the parameters…" | "We evaluate a battery rated at 10 MW and 10 MWh." |
| Section V-A, p. 6 | "the cross-seed standard deviation is minimized to 83.0%" | "the standard deviation across seeds fell by 83.0%, from \$2,645 to \$450" |
| Section V-E, pp. 7–8 | "losing −\$16.41/h" | "incurring a loss of \$16.41/h" |
| Figure 7 caption, p. 8 | "defender trained naively on adaptive ramps" | "classifier trained on naive attacks and tested on adaptive ramps" |

Standardise "Primary Test Window" and "Primary Test Period," "Rolling LP" and "Rolling-LP," and "break-even" and "breakeven." Use "24 h" as a quantity and "24-hour" as an adjective.

## Figures and tables

| Item | What to improve |
|---|---|
| Figures 1 and 2, p. 3 | Figure 2 appears above Figure 1. Reorder them if the layout permits. Simplify Figure 1 to the data-to-dispatch path and move benchmark scores into the results. In Figure 2, use "Stored energy (MWh)" if the plotted quantity is energy, or express state of charge as a fraction or percentage. Use more distinct line styles for overlapping traces. |
| Figures 3 and 4, pp. 5–6 | Enlarge the inset and legend in Figure 3 and distinguish the strongest curves by line style as well as colour. In Figure 4, use smaller markers, separate event strips, or a second zoomed panel to distinguish overlapping reference flags and model alerts. |
| Figure 5, p. 7 | Panel (a) says "mean ± SD, n = 5," but some benchmarks appear without error bars. Specify which bars represent five runs. In panel (b), use aligned panels for profit and win rate to simplify comparison. Define the counts in parentheses as the number of trades. |
| Figures 6 and 7, pp. 7–8 | In Figure 6, specify which operating setting produced the plotted precision values so readers can relate them to Tables IV and V. Add colour scales to Figure 7, with a zero-centred scale for recovery. Explain the rounded uncertainty values in parentheses and correct the caption's training-to-test direction. |
| Tables II, IV, and VI, pp. 6–8 | In Table II, separate spread-trade profit, win rate, and trade count or keep these values in Table III. In Table IV, expand "F1 / Con. / Or." in a note and separate damage from recovery. In Table VI, use "Recall" and "LP recovery (%)" as distinct column labels. |

The figures are sharp in the PDF. The main concern is readability in the final two-column layout. Start with the abstract, the baseline comparisons, and Figure 1.
