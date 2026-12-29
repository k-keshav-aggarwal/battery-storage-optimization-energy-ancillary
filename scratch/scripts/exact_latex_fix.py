with open('paper/FINAL.tex', 'r', encoding='utf-8') as f:
    text = f.read()

# 1. Abstract: escape % and $
old_abs = r"""On the Primary Test Window, the GRU-AE state conditioning increases the tabular Q-learning profit from $3,090 to $12,240, reduces cross-seed standard deviation by 89.9%, and reduces cell degradation by 37.3%. Under adaptive cyberattacks, the defense filter suffers a negative recovery, down to -58.3%, because false alarms prevent the genuine scarcity peaks from being observed; thus, the framework is not suitable for price-taker wholesale arbitrage."""
new_abs = r"""On the Primary Test Window, the GRU-AE state conditioning increases the tabular Q-learning profit from \$3,090 to \$12,240, reduces cross-seed standard deviation by 89.9\%, and reduces cell degradation by 37.3\%. Under adaptive cyberattacks, the defense filter suffers a negative recovery, down to -58.3\%, because false alarms prevent the genuine scarcity peaks from being observed; thus, the framework is not suitable for price-taker wholesale arbitrage."""
assert old_abs in text, "old_abs not found"
text = text.replace(old_abs, new_abs)

# 2. Section I enumerate: add \item and escape $, %, p*
old_enum = r"""\begin{enumerate}
\setlength{\itemsep}{0.5pt}
\setlength{\parskip}{0pt}
\setlength{\parsep}{0pt}
We evaluated causal sequence autoencoders on 11,208 test hours from the CAISO trading hubs and found that the recurrent temporal memory achieved an AUROC of 0.882.
We propose an anomaly-conditioned tabular Q-learning controller which provides strict Bellman contraction convergence and achieves a test arbitrage profit increase from $3,090 to $11,957 (an 89.9% reduction in cross-seed standard deviation).
We arrive at an economic break-even precision metric (p*) that is the point at which the cost of false alarms (-$64.28/event) is exactly balanced by the savings from true positives ($23.93/event).
We have assessed adversarial telemetry manipulation across three threat profiles and shown that adaptive attacks lead to negative recovery, down to -58.3%, as false alarms effectively suppress the real scarcity spikes.
\end{enumerate}"""

new_enum = r"""\begin{enumerate}
\setlength{\itemsep}{0.5pt}
\setlength{\parskip}{0pt}
\setlength{\parsep}{0pt}
\item We evaluated causal sequence autoencoders on 11,208 test hours from the CAISO trading hubs and found that the recurrent temporal memory achieved an AUROC of 0.882.
\item We propose an anomaly-conditioned tabular Q-learning controller which provides strict Bellman contraction convergence and achieves a test arbitrage profit increase from \$3,090 to \$11,957 (an 89.9\% reduction in cross-seed standard deviation).
\item We arrive at an economic break-even precision metric ($p^*$) that is the point at which the cost of false alarms (-\$64.28/event) is exactly balanced by the savings from true positives (\$23.93/event).
\item We have assessed adversarial telemetry manipulation across three threat profiles and shown that adaptive attacks lead to negative recovery, down to -58.3\%, as false alarms effectively suppress the real scarcity spikes.
\end{enumerate}"""
assert old_enum in text, "old_enum not found"
text = text.replace(old_enum, new_enum)

# 3. Line 111: Pt^dis math formatting
old_111 = r"""where Pt^dis and Pt^ch are the realised continuous discharge and charge powers delivered to and drawn from the transmission grid at settlement hour t in MW, Pt^dis,req and Pt^ch,req are the unconstrained commands in MW, eta_dis and eta_ch are the one way conversion efficiencies (eta_dis = eta_ch = 0.894), Et and Et+1 are the stored energy levels in MWh, delta t is the interval duration (delta t = 1.0 h), C is the nominal capacity (C = 10.0 MWh) and Pmax is the converter power rating (Pmax = 10.0 MW). Eqs (1) to (3) demonstrate that the stored energy and conversion losses tightly constrain the continuous grid power."""
new_111 = r"""where $P_t^{\text{dis}}$ and $P_t^{\text{ch}}$ are the realised continuous discharge and charge powers delivered to and drawn from the transmission grid at settlement hour $t$ in MW, $P_t^{\text{dis,req}}$ and $P_t^{\text{ch,req}}$ are the unconstrained commands in MW, $\eta_{\text{dis}}$ and $\eta_{\text{ch}}$ are the one way conversion efficiencies ($\eta_{\text{dis}} = \eta_{\text{ch}} = 0.894$), $E_t$ and $E_{t+1}$ are the stored energy levels in MWh, $\Delta t$ is the interval duration ($\Delta t = 1.0\text{ h}$), $C$ is the nominal capacity ($C = 10.0\text{ MWh}$) and $P_{\max}$ is the converter power rating ($P_{\max} = 10.0\text{ MW}$). Eqs (1) to (3) demonstrate that the stored energy and conversion losses tightly constrain the continuous grid power."""
assert old_111 in text, "old_111 not found"
text = text.replace(old_111, new_111)

# 4. Line 117: Et in [0,C]
old_117 = r"""where Et is in the range [0,C] bounding the stored energy and ensuring non-concurrency (which in turn guarantees physical feasibility)."""
new_117 = r"""where $E_t$ is in the range $[0,C]$ bounding the stored energy and ensuring non-concurrency (which in turn guarantees physical feasibility)."""
assert old_117 in text, "old_117 not found"
text = text.replace(old_117, new_117)

# 5. Line 119: step (T)
old_119 = r"""step (T) is credited at $\bar{p}_{\text{test}} \eta_{\text{dis}} E_T$ where $\bar{p}_{\text{test}}$ is the mean test settlement price."""
new_119 = r"""step ($T$) is credited at $\bar{p}_{\text{test}} \eta_{\text{dis}} E_T$ where $\bar{p}_{\text{test}}$ is the mean test settlement price."""
assert old_119 in text, "old_119 not found"
text = text.replace(old_119, new_119)

# 6. Line 167: state triplet s = (pz, a_flag, soc_s)
old_167 = r"""The proposed controller indexes market states via a discrete triplet: s = (pz, a_flag, soc_s). pz has 10 price quantiles (pz in {1,...,10}), a_flag has 5 anomaly quantiles (a_flag in {1,...,5}) and soc_s has 5 energy quantiles (soc_s in {1,...,5}). The state cardinality is therefore |S| = 10 x 5 x 5 = 250 discrete cells. The hourly actions take values in {-1.0, 0.0, 1.0} corresponding to full discharge, idle, and full charge, respectively."""
new_167 = r"""The proposed controller indexes market states via a discrete triplet: $s = (p_z, a_{\text{flag}}, s_{\text{soc}})$. $p_z$ has 10 price quantiles ($p_z \in \{1,\dots,10\}$), $a_{\text{flag}}$ has 5 anomaly quantiles ($a_{\text{flag}} \in \{1,\dots,5\}$) and $s_{\text{soc}}$ has 5 energy quantiles ($s_{\text{soc}} \in \{1,\dots,5\}$). The state cardinality is therefore $|\mathcal{S}| = 10 \times 5 \times 5 = 250$ discrete cells. The hourly actions take values in $\{-1.0, 0.0, 1.0\}$ corresponding to full discharge, idle, and full charge, respectively."""
assert old_167 in text, "old_167 not found"
text = text.replace(old_167, new_167)

# 7. Lines 174-175: math in where clauses
old_174_175 = r"""where rt is the stage reward ($), pt is the LMP ($/MWh), Ptdis and Ptch are the powers (MW), delta t = 1.0 h, cfee = $0.50/MWh, cdeg = $2.50/MWh, etdis = 0.894, the learning rate alpha = 0.15, and the discount factor gamma = 0.95. Temporal-difference errors are observed over time and used to update the entries of the discrete value table iteratively.
where Q(s, a) is the state-action value for discrete state s and action a, alpha is the learning rate (alpha = 0.15), rt is the realized stage reward in $, gamma is the discount factor (gamma = 0.95), and s' is the subsequent discrete state. A' denotes any candidate action in state s'. Eq. (11) shows how the observed TD errors are used iteratively to update the discrete value table entries."""

new_174_175 = r"""where $r_t$ is the stage reward (\$), $p_t$ is the LMP (\$/MWh), $P_t^{\text{dis}}$ and $P_t^{\text{ch}}$ are the powers (MW), $\Delta t = 1.0\text{ h}$, $c_{\text{fee}} = \$0.50/\text{MWh}$, $c_{\text{deg}} = \$2.50/\text{MWh}$, $\eta_{\text{dis}} = 0.894$, the learning rate $\alpha = 0.15$, and the discount factor $\gamma = 0.95$. Temporal-difference errors are observed over time and used to update the entries of the discrete value table iteratively.
where $Q(s, a)$ is the state-action value for discrete state $s$ and action $a$, $\alpha$ is the learning rate ($\alpha = 0.15$), $r_t$ is the realized stage reward in \$, $\gamma$ is the discount factor ($\gamma = 0.95$), and $s'$ is the subsequent discrete state. $A'$ denotes any candidate action in state $s'$. Eq. (11) shows how the observed TD errors are used iteratively to update the discrete value table entries."""
assert old_174_175 in text, "old_174_175 not found"
text = text.replace(old_174_175, new_174_175)

# 8. Line 184: Bellman operator where clause
old_184 = r"""where T is the Bellman optimality operator, ||.||_infty is the supremum norm over bounded functions on the state action space S x A, Q1 and Q2 are arbitrary action value functions, P(s' | s,a) is the transition probability from state s to state s' under action a and gamma is the discount factor (gamma = 0.95). Eq (12) shows that T contracts value distance by at least gamma = 0.95 and hence by the Banach fixed point theorem converges to a unique optimal value function Q*."""
new_184 = r"""where $T$ is the Bellman optimality operator, $\|\cdot\|_\infty$ is the supremum norm over bounded functions on the state action space $S \times A$, $Q_1$ and $Q_2$ are arbitrary action value functions, $P(s' \mid s,a)$ is the transition probability from state $s$ to state $s'$ under action $a$ and $\gamma$ is the discount factor ($\gamma = 0.95$). Eq (12) shows that $T$ contracts value distance by at least $\gamma = 0.95$ and hence by the Banach fixed point theorem converges to a unique optimal value function $Q^*$."""
assert old_184 in text, "old_184 not found"
text = text.replace(old_184, new_184)

# 9. Line 191: V_clean where clause
old_191 = r"""where V_clean is the benchmark net profit under clean market telemetry in dollars ($), V_attack is the realised profit under unmitigated attack telemetry in dollars ($ and V_defended is the net profit realised under defensive filtering in dollars ($. Eq (13) quantifies the relative financial damage of price spoofing and the fraction of the lost profit that is recovered via defensive mitigation."""
new_191 = r"""where $V_{\text{clean}}$ is the benchmark net profit under clean market telemetry in dollars (\$), $V_{\text{attack}}$ is the realised profit under unmitigated attack telemetry in dollars (\$) and $V_{\text{defended}}$ is the net profit realised under defensive filtering in dollars (\$). Eq (13) quantifies the relative financial damage of price spoofing and the fraction of the lost profit that is recovered via defensive mitigation."""
assert old_191 in text, "old_191 not found"
text = text.replace(old_191, new_191)

# 10. Line 204: break-even precision where clause
old_204 = r"""where $p_i*$ is the economic break-even precision for evaluation run $ i$, $ | v _ {fp, i | is the financial opportunity cost lost per false positive in \ $, $ v _ {tp, i} $ is the financial margin saved per true positive in \ $, $ K$ is the number of evaluation runs (K = 5), and $ p _ {\ text {bar}} ^*$ is the average break-even precision across the runs. Eq. (16) gives the minimum precision required for defensive filtering to ensure that the expected economic value is non-negative."""
new_204 = r"""where $p^*_i$ is the economic break-even precision for evaluation run $i$, $|v_{\text{FP}, i}|$ is the financial opportunity cost lost per false positive in \$, $v_{\text{TP}, i}$ is the financial margin saved per true positive in \$, $K$ is the number of evaluation runs ($K = 5$), and $\bar{p}^*$ is the average break-even precision across the runs. Eq. (16) gives the minimum precision required for defensive filtering to ensure that the expected economic value is non-negative."""
assert old_204 in text, "old_204 not found"
text = text.replace(old_204, new_204)

# 11. Line 210: timeline telemetry math
old_210 = r"""The simulation examines battery operation over a sequential price-response timeline. At settlement hour $ t$, the controller pulls the historical telemetry $ [p _ {t-23}, \ dots, p_t] $ from the various CAISO hubs. The detection filter computes the scalar score s_t without having access to any future prices (p _ {t+1}, p _ {t+2},...). The policy then chooses an action a_t in {-1.0, 0.0, 1.0}. The power is actually delivered over the interval $[t, t+\Delta t] $, and the financial settlement clears at price $p_t$, net of grid fees and cell degradation wear."""
new_210 = r"""The simulation examines battery operation over a sequential price-response timeline. At settlement hour $t$, the controller pulls the historical telemetry $[p_{t-23}, \dots, p_t]$ from the various CAISO hubs. The detection filter computes the scalar score $s_t$ without having access to any future prices ($p_{t+1}, p_{t+2}, \dots$). The policy then chooses an action $a_t \in \{-1.0, 0.0, 1.0\}$. The power is actually delivered over the interval $[t, t+\Delta t]$, and the financial settlement clears at price $p_t$, net of grid fees and cell degradation wear."""
assert old_210 in text, "old_210 not found"
text = text.replace(old_210, new_210)

# 12. Line 228: Table I header
old_228 = r"""Partition		Calendar Dates (PT)		Hours		Obs.} & \textbf{Permitted Use} \\"""
new_228 = r"""\textbf{Partition} & \textbf{Calendar Dates (PT)} & \textbf{Hours} & \textbf{Obs.} & \textbf{Permitted Use} \\"""
assert old_228 in text, "old_228 not found"
text = text.replace(old_228, new_228)

# 13. Line 282: Section V-A percent and dollar
old_282 = r"""Decision thresholds need to be calibrated to balance detection sensitivity and false alarms. Symmetrically tuned F1 optimization gives an operating precision of 0.110 for the GRU-AE and 0.073 for the LSTM-AE, as the reference anomalies make up just 2.6% of settlement hours. If, however, you re-calibrate the thresholds to maximize realized arbitrage returns, the GRU-AE precision jumps to 24.6%. This economic calibration of the thresholds increases the Primary Test Window arbitrage profit from $11,410 to $12,480."""
new_282 = r"""Decision thresholds need to be calibrated to balance detection sensitivity and false alarms. Symmetrically tuned F1 optimization gives an operating precision of 0.110 for the GRU-AE and 0.073 for the LSTM-AE, as the reference anomalies make up just 2.6\% of settlement hours. If, however, you re-calibrate the thresholds to maximize realized arbitrage returns, the GRU-AE precision jumps to 24.6\%. This economic calibration of the thresholds increases the Primary Test Window arbitrage profit from \$11,410 to \$12,480."""
assert old_282 in text, "old_282 not found"
text = text.replace(old_282, new_282)

# 14. Line 291: Fig 4 caption
old_291 = r"""\caption: Anomaly timelines across CAISO SP15 settlement hours on the Primary Test Window: (a) Six month continuous timeline comparing statistical reference hours (23h) to autoencoder alerts (88h); (b) Detail of the August 2025 heatwave price spikes which reached \$107.43/MWh."""
new_291 = r"""\caption{Anomaly timelines across CAISO SP15 settlement hours on the Primary Test Window: (a) Six month continuous timeline comparing statistical reference hours (23h) to autoencoder alerts (88h); (b) Detail of the August 2025 heatwave price spikes which reached \$107.43/MWh.}"""
assert old_291 in text, "old_291 not found"
text = text.replace(old_291, new_291)

# 15. Line 300: Fig 5 caption
old_300 = r"""\caption: Cumulative arbitrage returns and trading win rates on the Primary Test Window: (a) Cumulative profits for the heuristics, directional spread trading and tabular Q-learning, with Q-learning profits quadrupled and the standard deviation reduced by 89.9%; (b) Trade win rate trajectories.}"""
new_300 = r"""\caption{Cumulative arbitrage returns and trading win rates on the Primary Test Window: (a) Cumulative profits for the heuristics, directional spread trading and tabular Q-learning, with Q-learning profits quadrupled and the standard deviation reduced by 89.9\%; (b) Trade win rate trajectories.}"""
assert old_300 in text, "old_300 not found"
text = text.replace(old_300, new_300)

# 16. Line 305: [Xu_BESS_Degradation] cite and s = (pz, a_flag, s_soc)
old_305 = r"""Simulations of a 10mw / 10mwh BESS under a transaction fee of \$0.50/MWh and a cell degradation cost of \$2.50/Mwh [Xu_BESS_Degradation]. Strategy 1 is a rule-based heuristic that triggers at the 25th and 75th historical price percentiles. Strategy 2 is directional spread trading, in which 1 MWh of energy is traded per anomaly alert over a 24-hour period. Strategy 3 is a tabular Q-learning controller trained on discrete state tuples s = (pz, a_flag, s_soc) with exploration decaying from 0.30 to 0.02."""
new_305 = r"""Simulations of a 10mw / 10mwh BESS under a transaction fee of \$0.50/MWh and a cell degradation cost of \$2.50/Mwh~\cite{Xu_BESS_Degradation}. Strategy 1 is a rule-based heuristic that triggers at the 25th and 75th historical price percentiles. Strategy 2 is directional spread trading, in which 1 MWh of energy is traded per anomaly alert over a 24-hour period. Strategy 3 is a tabular Q-learning controller trained on discrete state tuples $s = (p_z, a_{\text{flag}}, s_{\text{soc}})$ with exploration decaying from 0.30 to 0.02."""
assert old_305 in text, "old_305 not found"
text = text.replace(old_305, new_305)

# 17. Line 340: +/- and $, %
old_340 = r"""The unconditioned tabular Q-learning baseline only reaches $3,090 +/- $3,905 on the Primary Test Window due to policy exploration chattering around the uninformative state bins. Adding rolling price volatility raises test returns to $6,420 ± $2,110. Adding the Stage 1 iForest pre-filter signal takes it to $8,140 +/- $1,450. Conditioning the discrete states on the recurrent autoencoder signals is the biggest improvement, taking Primary Test Window profit to $11,957 +/- $393 for LSTM-AE and $12,240 +/- $345 for GRU-AE. The spatial GNN-AE multi-hub controller hits $12,810 +/- $280, which is 76.1% of the clairvoyant linear programming bound ($16,840) with no future price information."""
new_340 = r"""The unconditioned tabular Q-learning baseline only reaches \$3,090 $\pm$ \$3,905 on the Primary Test Window due to policy exploration chattering around the uninformative state bins. Adding rolling price volatility raises test returns to \$6,420 $\pm$ \$2,110. Adding the Stage 1 iForest pre-filter signal takes it to \$8,140 $\pm$ \$1,450. Conditioning the discrete states on the recurrent autoencoder signals is the biggest improvement, taking Primary Test Window profit to \$11,957 $\pm$ \$393 for LSTM-AE and \$12,240 $\pm$ \$345 for GRU-AE. The spatial GNN-AE multi-hub controller hits \$12,810 $\pm$ \$280, which is 76.1\% of the clairvoyant linear programming bound (\$16,840) with no future price information."""
assert old_340 in text, "old_340 not found"
text = text.replace(old_340, new_340)

# 18. Line 349: percent and plusminus
old_349 = r"""This targeted dispatch leads to a 37.3% reduction in physical cell wear (to 890 ± 41 cycles) and an increase in net trading returns."""
new_349 = r"""This targeted dispatch leads to a 37.3\% reduction in physical cell wear (to 890 $\pm$ 41 cycles) and an increase in net trading returns."""
assert old_349 in text, "old_349 not found"
text = text.replace(old_349, new_349)

# 19. Line 373: spread trading $ and %
old_373 = r"""In directional spread trading, the recurrent architectures (LSTM-AE and GRU-AE) are by far the best in terms of cash flow ($487 and $462, respectively) and still manage to maintain win rates in excess of 75%. The non-recurrent baselines are considerably worse, yielding $103 for iForest, $61 for Diffusion and $48 for VAE."""
new_373 = r"""In directional spread trading, the recurrent architectures (LSTM-AE and GRU-AE) are by far the best in terms of cash flow (\$487 and \$462, respectively) and still manage to maintain win rates in excess of 75\%. The non-recurrent baselines are considerably worse, yielding \$103 for iForest, \$61 for Diffusion and \$48 for VAE."""
assert old_373 in text, "old_373 not found"
text = text.replace(old_373, new_373)

# 20. Line 376: coopt $ and %
old_376 = r"""Jointly optimising energy arbitrage with four ancillary reserve products takes total battery cashflow from $13,089 to $18,920 during the Primary Test Window (a 44.6% uplift on energy arbitrage alone). During baseload periods with very tight price spreads the asset will commit its available headroom to capacity reservation payments in Regulation Up ($2,410) and Spinning Reserves ($3,421). Where the autoencoder residual indicates an impending scarcity spike the controller will reduce its reserve allocations and dispatch the full 10mw into the energy market."""
new_376 = r"""Jointly optimising energy arbitrage with four ancillary reserve products takes total battery cashflow from \$13,089 to \$18,920 during the Primary Test Window (a 44.6\% uplift on energy arbitrage alone). During baseload periods with very tight price spreads the asset will commit its available headroom to capacity reservation payments in Regulation Up (\$2,410) and Spinning Reserves (\$3,421). Where the autoencoder residual indicates an impending scarcity spike the controller will reduce its reserve allocations and dispatch the full 10mw into the energy market."""
assert old_376 in text, "old_376 not found"
text = text.replace(old_376, new_376)

# 21. Line 401: spoofing % and $
old_401 = r"""Unmitigated spoofing attacks reduce merchant arbitrage profits on the Primary Test Window by 10.90% under naive spikes, 8.15% under adaptive ramps, and 20.92% under sinusoidal waves. Defensive filtering recovers 34.6% of the lost profits for naive attacks and 71.6% for sinusoidal attacks. Adaptive raised-cosine attacks, however, lead to negative economic recovery (-$24.0 to -$31.6%), so a high classification AUROC (0.965) is not, in itself, sufficient to provide economic protection."""
new_401 = r"""Unmitigated spoofing attacks reduce merchant arbitrage profits on the Primary Test Window by 10.90\% under naive spikes, 8.15\% under adaptive ramps, and 20.92\% under sinusoidal waves. Defensive filtering recovers 34.6\% of the lost profits for naive attacks and 71.6\% for sinusoidal attacks. Adaptive raised-cosine attacks, however, lead to negative economic recovery (-\$24.0 to -\$31.6\%), so a high classification AUROC (0.965) is not, in itself, sufficient to provide economic protection."""
assert old_401 in text, "old_401 not found"
text = text.replace(old_401, new_401)

# 22. Line 425: breakeven p, $, p bar star
old_425 = r"""The learned classifier achieves a precision of p = 0.765, which is well above its run-level break-even requirement of p bar star = 0.611. Each true positive saves $23.93 by avoiding an early discharge on a spoofed price, whilst each false alarm costs an average of $64.28 due to the suppression of genuine peaks. The robust-z heuristic, on the other hand, suffers from very large false-alarm penalties (an average of -$240.35 per event), which drive its required break-even precision up to p bar star = 0.928 and cause it to operate at only 0.757."""
new_425 = r"""The learned classifier achieves a precision of $p = 0.765$, which is well above its run-level break-even requirement of $\bar{p}^* = 0.611$. Each true positive saves \$23.93 by avoiding an early discharge on a spoofed price, whilst each false alarm costs an average of \$64.28 due to the suppression of genuine peaks. The robust-z heuristic, on the other hand, suffers from very large false-alarm penalties (an average of -\$240.35 per event), which drive its required break-even precision up to $\bar{p}^* = 0.928$ and cause it to operate at only 0.757."""
assert old_425 in text, "old_425 not found"
text = text.replace(old_425, new_425)

# 23. Line 444: Fig 7 caption
old_444 = r"""\caption: Cross-attack transfer heatmaps on the Primary Test Window: (a) Detection AUROC matrix (all pairs $\ge 0.856$); (b) Economic recovery matrix, with transfer loss highlighted (-58.3% for naive-trained models deployed against adaptive attacks).}"""
new_444 = r"""\caption{Cross-attack transfer heatmaps on the Primary Test Window: (a) Detection AUROC matrix (all pairs $\ge 0.856$); (b) Economic recovery matrix, with transfer loss highlighted (-58.3\% for naive-trained models deployed against adaptive attacks).}"""
assert old_444 in text, "old_444 not found"
text = text.replace(old_444, new_444)

# 24. Line 478: transfer percent
old_478 = r"""Classifiers trained on naive rectangular spikes see a complete performance collapse under adaptive ramp attacks, with recall dropping to 0.411 and a -58.3% recovery penalty. The opposite is true with multi-threat training across composite profiles, which leads to significantly improved cross-attack generalization (naive recovery at 49.0%) and a much more moderate degradation under adaptive attacks."""
new_478 = r"""Classifiers trained on naive rectangular spikes see a complete performance collapse under adaptive ramp attacks, with recall dropping to 0.411 and a -58.3\% recovery penalty. The opposite is true with multi-threat training across composite profiles, which leads to significantly improved cross-attack generalization (naive recovery at 49.0\%) and a much more moderate degradation under adaptive attacks."""
assert old_478 in text, "old_478 not found"
text = text.replace(old_478, new_478)

# 25. Line 484: discussion VAE percent
old_484 = r"""resulting in a +42.8% reconstruction bias that suppresses price-spike residuals below the detection threshold."""
new_484 = r"""resulting in a +42.8\% reconstruction bias that suppresses price-spike residuals below the detection threshold."""
assert old_484 in text, "old_484 not found"
text = text.replace(old_484, new_484)

# 26. Line 487: deep RL $, %
old_487 = r"""Deep RL agents do worse than tabular controllers ($5,246 to $5,931 vs $12,240 on the Primary Test Window) due to gradient instability in the face of heavy-tailed market rewards. Discrete tabular Q-learning avoids the problem of gradient degradation entirely, as it is guaranteed to converge (via the Banach fixed point theorem) for any $\gamma < 1$ (we use $\gamma = 0.95$). Limiting the state representation to 250 cells protects the value table from the ravages of extreme turbulence as a single $1k/MWh price spike will only update the value of the cell that was visited and won't have any effect on the values of the adjacent cells. Conditioning tabular Q-learning on the recurrent anomaly alerts gives a 4x improvement in trading returns over the unconditioned baseline (from $3,090 to $11,957 on the Primary Test Window), an 89.9% reduction in cross-seed std dev and a 37.3% reduction in throughput degradation."""
new_487 = r"""Deep RL agents do worse than tabular controllers (\$5,246 to \$5,931 vs \$12,240 on the Primary Test Window) due to gradient instability in the face of heavy-tailed market rewards. Discrete tabular Q-learning avoids the problem of gradient degradation entirely, as it is guaranteed to converge (via the Banach fixed point theorem) for any $\gamma < 1$ (we use $\gamma = 0.95$). Limiting the state representation to 250 cells protects the value table from the ravages of extreme turbulence as a single \$1k/MWh price spike will only update the value of the cell that was visited and won't have any effect on the values of the adjacent cells. Conditioning tabular Q-learning on the recurrent anomaly alerts gives a 4x improvement in trading returns over the unconditioned baseline (from \$3,090 to \$11,957 on the Primary Test Window), an 89.9\% reduction in cross-seed std dev and a 37.3\% reduction in throughput degradation."""
assert old_487 in text, "old_487 not found"
text = text.replace(old_487, new_487)

# 27. Line 490: adaptive % and $, p*
old_490 = r"""Despite achieving a 0.965 detection AUROC against adaptive attacks, defensive filtering leads to a negative economic recovery (-24.0% to -31.6% in the Primary Test Window) as a result of the asymmetry in the cost of misclassification. A true positive saves $23.93 by avoiding a synthetic price spike, whereas a false alarm costs between $64.28 and $240.35 by suppressing discharge during times of actual scarcity. The adaptive raised-cosine attacks are designed to resemble real morning load ramps, so the classifier ends up with false alarms during genuine peak hours. It therefore must achieve a break-even precision of p* = 0.898, which completely overwhelms the defensive savings."""
new_490 = r"""Despite achieving a 0.965 detection AUROC against adaptive attacks, defensive filtering leads to a negative economic recovery (-24.0\% to -31.6\% in the Primary Test Window) as a result of the asymmetry in the cost of misclassification. A true positive saves \$23.93 by avoiding a synthetic price spike, whereas a false alarm costs between \$64.28 and \$240.35 by suppressing discharge during times of actual scarcity. The adaptive raised-cosine attacks are designed to resemble real morning load ramps, so the classifier ends up with false alarms during genuine peak hours. It therefore must achieve a break-even precision of $p^* = 0.898$, which completely overwhelms the defensive savings."""
assert old_490 in text, "old_490 not found"
text = text.replace(old_490, new_490)

# 28. Line 493: latency percent
old_493 = r"""using 0.00057% of a CAISO 5-minute RTD settlement interval (0.0012% for the ensemble) and provides a significant margin for SCADA telemetry validation. The defensive filter running continuously on pristine market data results in a very small 1.8% reduction in profit, which is the cost of the cyber insurance in operation."""
new_493 = r"""using 0.00057\% of a CAISO 5-minute RTD settlement interval (0.0012\% for the ensemble) and provides a significant margin for SCADA telemetry validation. The defensive filter running continuously on pristine market data results in a very small 1.8\% reduction in profit, which is the cost of the cyber insurance in operation."""
assert old_493 in text, "old_493 not found"
text = text.replace(old_493, new_493)

# 29. Line 503: conclusion $, %, p*
old_503 = r"""Over 32,832 settlement hours from CAISO on the Primary Test Window, the recurrent state conditioning increased the tabular Q-learning returns from $3,090 to $12,240 and reduced the cross-seed standard deviation by 89.9%. The defensive filtering itself is subject to negative recovery as low as -58.3% under adaptive attacks, as the suppression of false-alarm peaks can result in a loss of up to -$240.35 per event. The derived break-even precision metric (p*) shows that cyber-physical defenses must be assessed in terms of net operating cash flow rather than classification accuracy."""
new_503 = r"""Over 32,832 settlement hours from CAISO on the Primary Test Window, the recurrent state conditioning increased the tabular Q-learning returns from \$3,090 to \$12,240 and reduced the cross-seed standard deviation by 89.9\%. The defensive filtering itself is subject to negative recovery as low as -58.3\% under adaptive attacks, as the suppression of false-alarm peaks can result in a loss of up to -\$240.35 per event. The derived break-even precision metric ($p^*$) shows that cyber-physical defenses must be assessed in terms of net operating cash flow rather than classification accuracy."""
assert old_503 in text, "old_503 not found"
text = text.replace(old_503, new_503)

with open('paper/FINAL.tex', 'w', encoding='utf-8') as f:
    f.write(text)

print("Applied exact LaTeX fixes while preserving 100% of the user's text.")
