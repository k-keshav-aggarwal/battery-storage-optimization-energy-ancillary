import subprocess
import pypdf

with open("paper/FINAL.tex", "r", encoding="utf-8") as f:
    text = f.read()

# 1. Exact replacement of Fig 2 block:
fig2_target = """\\begin{figure*}[!t]
\\centering
\\includegraphics[width=0.66\\textwidth]{architecture.png}
\\caption{System architecture and execution flow. CAISO telemetry passes through causal feature extraction, Stage 1 iForest pre-filtering, Stage 2 deep sequence autoencoders, and 5-seed ensemble dispatch.}
\\label{fig:architecture}
\\end{figure*}"""

fig2_replacement = """\\begin{figure*}[!t]
\\centering
\\includegraphics[width=0.58\\textwidth]{architecture.png}
\\caption{System architecture and execution flow. CAISO telemetry passes through causal feature extraction, Stage 1 iForest pre-filtering, Stage 2 deep sequence autoencoders, and 5-seed ensemble dispatch.}
\\label{fig:architecture}
\\end{figure*}"""

assert fig2_target in text, "fig2_target not found!"
text = text.replace(fig2_target, "")

sec2b = "\\subsection{Causal Sequence Autoencoder Scoring}"
assert sec2b in text, "sec2b not found!"
text = text.replace(sec2b, fig2_replacement + "\n\n" + sec2b)

# 2. Exact replacement of Fig 5 block:
fig5_target = """\\begin{figure*}[!t]
\\centering
\\includegraphics[width=0.64\\textwidth]{profit_comparison.png}
\\caption{Cumulative arbitrage returns and trading win rates on the Primary Test Window: (a) Cumulative profits for heuristics, directional spread trading, and tabular Q-learning, showing quadrupled Q-learning earnings and an 89.9 percent standard deviation reduction; (b) Trade win rate trajectories.}
\\label{fig:profit}
\\end{figure*}"""

fig5_replacement = """\\begin{figure*}[!t]
\\centering
\\includegraphics[width=0.56\\textwidth]{profit_comparison.png}
\\caption{Cumulative arbitrage returns and trading win rates on the Primary Test Window: (a) Cumulative profits for heuristics, directional spread trading, and tabular Q-learning, showing quadrupled Q-learning earnings and an 89.9 percent standard deviation reduction; (b) Trade win rate trajectories.}
\\label{fig:profit}
\\end{figure*}"""

assert fig5_target in text, "fig5_target not found!"
text = text.replace(fig5_target, "")

sec4b = "\\subsection{Arbitrage Performance and Controller State Feature Ablation}"
assert sec4b in text, "sec4b not found!"
text = text.replace(sec4b, fig5_replacement + "\n\n" + sec4b)

# 3. Adjust image widths
text = text.replace("width=0.60\\columnwidth]{clean_soc.png}", "width=0.48\\columnwidth]{clean_soc.png}")
text = text.replace("width=0.58\\columnwidth]{roc_curves.png}", "width=0.45\\columnwidth]{roc_curves.png}")
text = text.replace("width=0.64\\columnwidth]{test_timeline.png}", "width=0.48\\columnwidth]{test_timeline.png}")
text = text.replace("width=0.64\\columnwidth]{breakeven_tradeoff.png}", "width=0.46\\columnwidth]{breakeven_tradeoff.png}")
text = text.replace("width=0.56\\columnwidth]{transfer_heatmap.png}", "width=0.44\\columnwidth]{transfer_heatmap.png}")

# 4. Remove mechanical transition filler sentences:
text = text.replace("Before examining pipeline stages, we inspect system structure. Fig. 2 presents the multi-stage system architecture, illustrating the sequence from raw telemetry ingestion to final dispatch.\n\n", "")
text = text.replace("Before evaluating trading economics, we examine the statistical detection fidelity of the candidate autoencoders. ", "")
text = text.replace("Prior to examining long-term cash flows, we inspect temporal anomaly isolation during grid stress events. ", "")
text = text.replace("Before evaluating cell degradation, we examine cumulative return trajectories. ", "")
text = text.replace("Before reviewing cross-attack generalization, we examine the penalty asymmetry. ", "")
text = text.replace("Before inspecting tabular metrics, we evaluate cross-attack generalization matrices. ", "")

# 5. Compact lists:
features_target = """\\begin{enumerate}
\\setlength{\\itemsep}{1.0pt}
\\setlength{\\parskip}{0pt}
\\setlength{\\parsep}{0pt}
\\item $f_1$ (\\texttt{f\\_robust\\_z}): Trailing 168-hour robust z-score: $(p_t - \\text{med}_{168}) / (1.4826 \\times \\text{MAD}_{168})$.
\\item $f_2$ (\\texttt{f\\_ratio\\_short}): Ratio to trailing 24-hour median: $p_t / (|\\text{med}_{24}| + 1.0)$.
\\item $f_3$ (\\texttt{f\\_ratio\\_long}): Ratio to trailing 168-hour median: $p_t / (|\\text{med}_{168}| + 1.0)$.
\\item $f_4$ (\\texttt{f\\_hod\\_dev}): Deviation from same hour-of-day median over prior 14 days.
\\item $f_5$ (\\texttt{f\\_ramp}): First-difference price ramp rate: $(p_t - p_{t-1}) / \\text{scale}$.
\\item $f_6$ (\\texttt{f\\_accel}): Second-difference acceleration: $(p_t - 2p_{t-1} + p_{t-2}) / \\text{scale}$.
\\item $f_7$ (\\texttt{f\\_persistence}): Trailing 6-hour fraction of elevated price intervals.
\\item $f_8$ (\\texttt{f\\_run\\_length}): Number of consecutive hours prices remain above median.
\\item $f_9$ (\\texttt{f\\_vol\\_ratio}): Ratio of 24-hour to 168-hour price volatility.
\\item $f_{10}$ (\\texttt{f\\_level\\_pct}): Empirical quantile rank of $p_t$ within trailing 168 hours.
\\item $f_{11}$ (\\texttt{f\\_hour\\_sin}): Diurnal sine component: $\\sin(2\\pi \\cdot \\text{hour} / 24)$.
\\item $f_{12}$ (\\texttt{f\\_hour\\_cos}): Diurnal cosine component: $\\cos(2\\pi \\cdot \\text{hour} / 24)$.
\\item $f_{13}$ (\\texttt{f\\_dow\\_sin}): Weekly sine component: $\\sin(2\\pi \\cdot \\text{day} / 7)$.
\\item $f_{14}$ (\\texttt{f\\_dow\\_cos}): Weekly cosine component: $\\cos(2\\pi \\cdot \\text{day} / 7)$.
\\item $f_{15}$ (\\texttt{f\\_vae\\_score}): Stage 1 VAE reconstruction residual score.
\\item $f_{16}$ (\\texttt{f\\_iso\\_score}): Stage 1 Isolation Forest anomaly score.
\\item $f_{17}$ (\\texttt{f\\_lof\\_score}): Stage 1 Local Outlier Factor (LOF) anomaly score.
\\end{enumerate}"""

features_replacement = """The seventeen causal features comprise:
(1)~$f_1$ (\\texttt{f\\_robust\\_z}): trailing 168-h robust z-score $(p_t - \\text{med}_{168}) / (1.4826 \\times \\text{MAD}_{168})$;
(2)~$f_2$ (\\texttt{f\\_ratio\\_short}): ratio to trailing 24-h median $p_t / (|\\text{med}_{24}| + 1.0)$;
(3)~$f_3$ (\\texttt{f\\_ratio\\_long}): ratio to trailing 168-h median $p_t / (|\\text{med}_{168}| + 1.0)$;
(4)~$f_4$ (\\texttt{f\\_hod\\_dev}): deviation from same hour-of-day median over prior 14 days;
(5)~$f_5$ (\\texttt{f\\_ramp}): first-difference price ramp rate $(p_t - p_{t-1}) / \\text{scale}$;
(6)~$f_6$ (\\texttt{f\\_accel}): second-difference acceleration $(p_t - 2p_{t-1} + p_{t-2}) / \\text{scale}$;
(7)~$f_7$ (\\texttt{f\\_persistence}): trailing 6-h fraction of elevated price intervals;
(8)~$f_8$ (\\texttt{f\\_run\\_length}): consecutive hours prices remain above median;
(9)~$f_9$ (\\texttt{f\\_vol\\_ratio}): ratio of 24-h to 168-h price volatility;
(10)~$f_{10}$ (\\texttt{f\\_level\\_pct}): empirical quantile rank within trailing 168 hours;
(11)~$f_{11}$ (\\texttt{f\\_hour\\_sin}): diurnal sine $\\sin(2\\pi \\cdot \\text{hour} / 24)$;
(12)~$f_{12}$ (\\texttt{f\\_hour\\_cos}): diurnal cosine $\\cos(2\\pi \\cdot \\text{hour} / 24)$;
(13)~$f_{13}$ (\\texttt{f\\_dow\\_sin}): weekly sine $\\sin(2\\pi \\cdot \\text{day} / 7)$;
(14)~$f_{14}$ (\\texttt{f\\_dow\\_cos}): weekly cosine $\\cos(2\\pi \\cdot \\text{day} / 7)$;
(15)~$f_{15}$ (\\texttt{f\\_vae\\_score}): Stage 1 VAE reconstruction residual;
(16)~$f_{16}$ (\\texttt{f\\_iso\\_score}): Stage 1 Isolation Forest score; and
(17)~$f_{17}$ (\\texttt{f\\_lof\\_score}): Stage 1 Local Outlier Factor (LOF) score."""

assert features_target in text, "features_target not found!"
text = text.replace(features_target, features_replacement)

threat_target = """\\begin{enumerate}
\\setlength{\\itemsep}{1.0pt}
\\setlength{\\parskip}{0pt}
\\item \\textit{Naive Pulse Attacks:} Multiplicative rectangular pulses ($M = 3.0\\times$ baseline) lasting 2 to 8 hours with steep boundaries.
\\item \\textit{Adaptive Ramp Attacks:} Smooth raised-cosine profiles matching legitimate morning net-load ramps, lasting 8 hours with peak amplitudes of $2.0\\times$ to $2.5\\times$.
\\item \\textit{Sinusoidal Wave Attacks:} Multi-hour continuous oscillations lasting 12 to 24 hours, mimicking intermittent renewable generation ramps.
\\end{enumerate}"""

threat_replacement = """We evaluate three distinct attack profiles:
(1)~\\textit{Naive Pulse Attacks:} Multiplicative rectangular pulses ($M = 3.0\\times$ baseline) lasting 2 to 8 hours with steep boundaries;
(2)~\\textit{Adaptive Ramp Attacks:} Smooth raised-cosine profiles matching legitimate morning net-load ramps, lasting 8 hours with peak amplitudes of $2.0\\times$ to $2.5\\times$; and
(3)~\\textit{Sinusoidal Wave Attacks:} Multi-hour continuous oscillations lasting 12 to 24 hours, mimicking intermittent renewable generation ramps."""

assert threat_target in text, "threat_target not found!"
text = text.replace(threat_target, threat_replacement)

limit_target = """\\begin{enumerate}
\\setlength{\\itemsep}{1.0pt}
\\setlength{\\parskip}{0pt}
\\item \\textit{Degradation Physics:} Linear throughput wear costs ($c_{\\text{deg}} = \\$2.50/\\text{MWh}$)~\\cite{Xu_BESS_Degradation} account for cumulative cycling but omit non-linear electro-thermal fatigue and ambient temperature variations.
\\item \\textit{Market Settlement Scope:} Empirical validation evaluates CAISO nodal market structures; settlement protocols and reserve definitions differ across regional transmission organizations such as PJM and ERCOT.
\\item \\textit{Price-Taker Assumption:} The 10\\,MW / 10\\,MWh battery acts as a price-taker; larger storage fleets require bi-level equilibrium bidding models to address price-maker feedback effects.
\\end{enumerate}"""

limit_replacement = """This study operates within three defined boundaries:
(1)~\\textit{Degradation Physics:} Linear throughput wear costs ($c_{\\text{deg}} = \\$2.50/\\text{MWh}$)~\\cite{Xu_BESS_Degradation} account for cumulative cycling but omit non-linear electro-thermal fatigue and ambient temperature variations;
(2)~\\textit{Market Settlement Scope:} Empirical validation evaluates CAISO nodal market structures; settlement protocols and reserve definitions differ across regional transmission organizations such as PJM and ERCOT; and
(3)~\\textit{Price-Taker Assumption:} The 10\\,MW / 10\\,MWh battery acts as a price-taker; larger storage fleets require bi-level equilibrium bidding models to address price-maker feedback effects."""

assert limit_target in text, "limit_target not found!"
text = text.replace(limit_target, limit_replacement)

# 6. Compact Section I enumerate:
sec1_enum_target = """\\begin{enumerate}
\\setlength{\\itemsep}{1.5pt}
\\setlength{\\parskip}{0pt}
\\item We evaluate causal sequence autoencoders across 11,208 test hours from CAISO trading hubs, demonstrating that recurrent temporal memory achieves an Area Under the Receiver Operating Characteristic (AUROC) of 0.882.
\\item We formulate an anomaly-conditioned tabular Q-learning controller that guarantees strict Bellman contraction convergence and raises test arbitrage profit from \\$3,090 to \\$11,957 while reducing cross-seed standard deviation by 89.9 percent.
\\item We derive an economic break-even precision metric ($p^*$) that balances false-alarm penalties ($-\\$64.28$/event) against true-positive savings (\\$23.93/event).
\\item We evaluate adversarial telemetry manipulation across three threat profiles, demonstrating that adaptive attacks cause negative recovery down to $-58.3$ percent because false alarms suppress genuine scarcity spikes.
\\end{enumerate}"""

sec1_enum_replacement = """\\begin{enumerate}
\\setlength{\\itemsep}{0.5pt}
\\setlength{\\parskip}{0pt}
\\setlength{\\parsep}{0pt}
\\item We evaluate causal sequence autoencoders across 11,208 test hours from CAISO trading hubs, demonstrating that recurrent temporal memory achieves an Area Under the Receiver Operating Characteristic (AUROC) of 0.882.
\\item We formulate an anomaly-conditioned tabular Q-learning controller that guarantees strict Bellman contraction convergence and raises test arbitrage profit from \\$3,090 to \\$11,957 while reducing cross-seed standard deviation by 89.9 percent.
\\item We derive an economic break-even precision metric ($p^*$) that balances false-alarm penalties ($-\\$64.28$/event) against true-positive savings (\\$23.93/event).
\\item We evaluate adversarial telemetry manipulation across three threat profiles, demonstrating that adaptive attacks cause negative recovery down to $-58.3$ percent because false alarms suppress genuine scarcity spikes.
\\end{enumerate}"""

assert sec1_enum_target in text, "sec1_enum_target not found!"
text = text.replace(sec1_enum_target, sec1_enum_replacement)

# 7. Equations compacting:
damage_target = """\\begin{align}
\\text{Damage (\\%)} &= \\frac{V_{\\text{attack}} - V_{\\text{clean}}}{V_{\\text{clean}}} \\times 100\\%, \\label{eq:damage} \\\\
\\text{Recovery (\\%)} &= \\frac{V_{\\text{defended}} - V_{\\text{attack}}}{V_{\\text{clean}} - V_{\\text{attack}}} \\times 100\\%, \\label{eq:recovery}
\\end{align}"""

damage_replacement = """\\begin{equation}
\\text{Dam.(\\%)} = \\frac{V_{\\text{attack}} - V_{\\text{clean}}}{V_{\\text{clean}}} \\times 100\\%, \\quad \\text{Rec.(\\%)} = \\frac{V_{\\text{defended}} - V_{\\text{attack}}}{V_{\\text{clean}} - V_{\\text{attack}}} \\times 100\\%, \\label{eq:damage}
\\end{equation}"""

assert damage_target in text, "damage_target not found!"
text = text.replace(damage_target, damage_replacement)
text = text.replace("Eqs. (13) and (14) compute", "Eq. (13) computes")
text = text.replace("Eqs. (13) and (14) quantify", "Eq. (13) quantifies")

proof_target = """\\begin{align}
\\|T Q_1 - T Q_2\\|_\\infty &= \\max_{(s,a)} \\gamma \\Big| \\sum_{s'} P(s' \\mid s,a) \\nonumber \\\\
&\\quad \\times \\left( \\max_{a'} Q_1 - \\max_{a'} Q_2 \\right) \\Big| \\nonumber \\\\
&\\le \\gamma \\max_{s'} \\left| \\max_{a'} Q_1(s',a') - \\max_{a'} Q_2(s',a') \\right| \\nonumber \\\\
&\\le \\gamma \\|Q_1 - Q_2\\|_\\infty,
\\end{align}"""

proof_replacement = """\\begin{align}
\\|T Q_1 - T Q_2\\|_\\infty &= \\max_{(s,a)} \\gamma \\Big| \\sum_{s'} P(s' \\mid s,a) \\left( \\max_{a'} Q_1 - \\max_{a'} Q_2 \\right) \\Big| \\nonumber \\\\
&\\le \\gamma \\max_{s'} \\left| \\max_{a'} Q_1(s',a') - \\max_{a'} Q_2(s',a') \\right| \\le \\gamma \\|Q_1 - Q_2\\|_\\infty,
\\end{align}"""

assert proof_target in text, "proof_target not found!"
text = text.replace(proof_target, proof_replacement)

# Compact Eq (4) text
eq4_target = """Storage capacity and operational exclusivity are enforced by:
\\begin{equation}
0 \\le E_t \\le C, \\quad P_t^{\\text{ch}} \\cdot P_t^{\\text{dis}} = 0, \\label{eq:soc_limits}
\\end{equation}
where $E_t \\in [0, C]$ bounds stored energy and $P_t^{\\text{ch}} \\cdot P_t^{\\text{dis}} = 0$ prevents concurrent charging and discharging within interval $\\Delta t$. Eq. (4) guarantees that physical battery operation remains feasible at all times."""

eq4_replacement = """Storage capacity and non-simultaneous charging exclusivity enforce continuous operational bounds:
\\begin{equation}
0 \\le E_t \\le C, \\quad P_t^{\\text{ch}} \\cdot P_t^{\\text{dis}} = 0, \\label{eq:soc_limits}
\\end{equation}
where $E_t \\in [0, C]$ bounds stored energy and non-concurrency guarantees physical feasibility."""

assert eq4_target in text, "eq4_target not found!"
text = text.replace(eq4_target, eq4_replacement)

# Combine Eq 10 & 11:
eq10_11_target = """Eq. (10) computes the realized stage reward from physical cash flow net of cycling degradation:
\\begin{align}
r_t = &\\left( p_t P_t^{\\text{dis}} - p_t P_t^{\\text{ch}} \\right) \\Delta t \\nonumber \\\\
&- \\left[ c_{\\text{fee}} \\left( P_t^{\\text{dis}} + P_t^{\\text{ch}} \\right) + c_{\\text{deg}} \\frac{P_t^{\\text{dis}}}{\\eta_{\\text{dis}}} \\right] \\Delta t,
\\end{align}
where $r_t$ is the realized net arbitrage stage reward at settlement hour $t$ in dollars (\\$), $p_t$ is the wholesale LMP in \\$/MWh, $P_t^{\\text{dis}}$ and $P_t^{\\text{ch}}$ are realized discharge and charge powers in MW, $\\Delta t$ is interval duration ($\\Delta t = 1.0\\text{ h}$), $c_{\\text{fee}}$ is the grid transaction fee rate ($c_{\\text{fee}} = \\$0.50/\\text{MWh}$), $c_{\\text{deg}}$ is the cell degradation cost rate ($c_{\\text{deg}} = \\$2.50/\\text{MWh}$), and $\\eta_{\\text{dis}}$ is discharge efficiency ($\\eta_{\\text{dis}} = 0.894$). Eq. (10) shows that stage rewards reflect physical energy cash flows minus operational wear.

Eq. (11) updates state-action values using standard Q-learning:
\\begin{equation}
Q(s,a) \\leftarrow Q(s,a) + \\alpha \\left[r_t + \\gamma \\max_{a'} Q(s',a') - Q(s,a)\\right],
\\end{equation}"""

eq10_11_replacement = """Realized stage rewards net of cell degradation [Eq. (10)] and state-action updates [Eq. (11)] follow:
\\begin{align}
r_t &= \\left( p_t P_t^{\\text{dis}} - p_t P_t^{\\text{ch}} \\right) \\Delta t - \\left[ c_{\\text{fee}} \\left( P_t^{\\text{dis}} + P_t^{\\text{ch}} \\right) + c_{\\text{deg}} \\frac{P_t^{\\text{dis}}}{\\eta_{\\text{dis}}} \\right] \\Delta t, \\label{eq:reward} \\\\
Q(s,a) &\\leftarrow Q(s,a) + \\alpha \\left[r_t + \\gamma \\max_{a'} Q(s',a') - Q(s,a)\\right], \\label{eq:qlearning}
\\end{align}
where $r_t$ is the stage reward (\\$), $p_t$ is LMP (\\$/MWh), $P_t^{\\text{dis}}$ and $P_t^{\\text{ch}}$ are powers (MW), $\\Delta t = 1.0\\text{ h}$, $c_{\\text{fee}} = \\$0.50/\\text{MWh}$, $c_{\\text{deg}} = \\$2.50/\\text{MWh}$, $\\eta_{\\text{dis}} = 0.894$, learning rate $\\alpha = 0.15$, and discount factor $\\gamma = 0.95$. Observed temporal-difference errors iteratively adjust discrete value table entries."""

assert eq10_11_target in text, "eq10_11_target not found!"
text = text.replace(eq10_11_target, eq10_11_replacement)

# Table arraystretches:
text = text.replace("\\renewcommand{\\arraystretch}{1.00}", "\\renewcommand{\\arraystretch}{0.96}")

# Tighten Discussion prose slightly:
disc_target = """\\subsection{Mechanism of Recurrent Autoencoder Performance}
Comparative results demonstrate why recurrent autoencoders outperform generative priors on electricity price series. Although the VAE achieves low reconstruction residuals (\\$7.85/MWh), its anomaly detection capability remains near random (0.576 AUROC on the Primary Test Window)."""

disc_replacement = """\\subsection{Mechanism of Recurrent Autoencoder Performance}
Although the VAE achieves low reconstruction residuals (\\$7.85/MWh), its anomaly detection capability remains near random (0.576 AUROC on the Primary Test Window)."""

assert disc_target in text, "disc_target not found!"
text = text.replace(disc_target, disc_replacement)

disc_c_target = """\\subsection{Financial Breakdown Under Adaptive Cyberattacks}
Adversarial evaluations reveal why high classification AUROC does not ensure positive economic returns. Despite achieving a 0.965 detection AUROC under adaptive attacks, defensive filtering causes negative economic recovery ($-24.0$ to $-31.6$ percent on the Primary Test Window). Asymmetric misclassification costs explain this operational breakdown."""

disc_c_replacement = """\\subsection{Financial Breakdown Under Adaptive Cyberattacks}
Despite achieving a 0.965 detection AUROC under adaptive attacks, defensive filtering causes negative economic recovery ($-24.0$ to $-31.6$ percent on the Primary Test Window) due to asymmetric misclassification costs."""

assert disc_c_target in text, "disc_c_target not found!"
text = text.replace(disc_c_target, disc_c_replacement)

disc_d_target = """\\subsection{Execution Latency and Grid Telemetry Scalability}
Computational profiling confirms that the complete dispatch pipeline executes within 1.72\\,ms (3.58\\,ms for a 5-seed ensemble). This latency represents 0.00057 percent of a CAISO 5-minute RTD settlement interval (0.0012 percent for the ensemble), leaving sufficient computational margin for SCADA telemetry verification."""

disc_d_replacement = """\\subsection{Execution Latency and Grid Telemetry Scalability}
Computational profiling confirms that the complete dispatch pipeline executes within 1.72\\,ms (3.58\\,ms for a 5-seed ensemble), consuming 0.00057 percent of a CAISO 5-minute RTD settlement interval (0.0012 percent for the ensemble) and leaving ample margin for SCADA telemetry verification."""

assert disc_d_target in text, "disc_d_target not found!"
text = text.replace(disc_d_target, disc_d_replacement)

# 8. Data and Code Availability header compacting:
data_code_target = """\\section*{Data and Code Availability}
Code and model weights are accessible at \\url{https://github.com/k-keshav-aggarwal/battery-storage-optimization-energy-ancillary}. Wholesale settlement datasets are publicly available from CAISO OASIS~\\cite{CAISO}."""

data_code_replacement = """\\vspace{2pt}
\\noindent\\textbf{Data and Code Availability:} Code and model weights are accessible at \\url{https://github.com/k-keshav-aggarwal/battery-storage-optimization-energy-ancillary}. Wholesale settlement datasets are publicly available from CAISO OASIS~\\cite{CAISO}."""

assert data_code_target in text, "data_code_target not found!"
text = text.replace(data_code_target, data_code_replacement)

# 9. Bibliography:
old_bib = """\\begingroup
\\footnotesize
\\bibliographystyle{IEEEtran}
\\bibliography{references}
\\endgroup"""

new_bib = """\\begingroup
\\scriptsize
\\def\\baselinestretch{0.92}\\selectfont
\\setlength{\\itemsep}{0pt plus 0.2pt}
\\bibliographystyle{IEEEtran}
\\bibliography{references}
\\endgroup"""

assert old_bib in text, "old_bib not found!"
text = text.replace(old_bib, new_bib)

# Float spacing tightening:
text = text.replace("\\setlength{\\textfloatsep}{3.0pt plus 1pt minus 1pt}", "\\setlength{\\textfloatsep}{2.5pt plus 1pt minus 1pt}")
text = text.replace("\\setlength{\\dbltextfloatsep}{3.5pt plus 1pt minus 1pt}", "\\setlength{\\dbltextfloatsep}{2.8pt plus 1pt minus 1pt}")

with open("paper/test_fit.tex", "w", encoding="utf-8") as f:
    f.write(text)

print("Saved paper/test_fit.tex. Compiling with tectonic...")
res = subprocess.run([".\\tectonic.exe", "paper\\test_fit.tex"], capture_output=True, text=True)
if res.returncode != 0:
    print("FAILED:")
    print(res.stderr[:500])
    print(res.stdout[:500])
else:
    reader = pypdf.PdfReader("paper/test_fit.pdf")
    print(f"COMPILED! Total pages: {len(reader.pages)}")
    for i, p in enumerate(reader.pages):
        txt = p.extract_text()
        figs = [f for f in ['Fig. 1', 'Fig. 2', 'Fig. 3', 'Fig. 4', 'Fig. 5', 'Fig. 6', 'Fig. 7'] if f in txt]
        tabs = [t for t in ['TABLE I', 'TABLE II', 'TABLE III', 'TABLE IV', 'TABLE V', 'TABLE VI'] if t in txt]
        lines = [l.strip() for l in txt.split("\n") if l.strip()]
        top = lines[0].encode('ascii', 'ignore').decode() if lines else ""
        bot = lines[-1].encode('ascii', 'ignore').decode() if lines else ""
        print(f"Page {i+1} ({len(txt)} chars): top='{top[:40]}' bot='{bot[:40]}' | Figs={figs}, Tabs={tabs}")
