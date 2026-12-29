import re
import subprocess
import pypdf

def compile_and_check(tex_content, name):
    tex_path = f'paper/{name}.tex'
    pdf_path = f'paper/{name}.pdf'
    with open(tex_path, 'w', encoding='utf-8') as f:
        f.write(tex_content)
    res = subprocess.run(['.\\tectonic.exe', tex_path], capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[{name}] FAILED: {res.stderr[-300:]}")
        return None
    r = pypdf.PdfReader(pdf_path)
    print(f"[{name}] Total pages: {len(r.pages)}")
    for i, p in enumerate(r.pages):
        txt = p.extract_text()
        print(f"  Page {i+1}: {len(txt)} chars")
    return len(r.pages)

# Base text
with open('paper/FINAL.tex', 'r', encoding='utf-8') as f:
    text = f.read()

# Let's test even larger images:
# clean_soc: 0.92\columnwidth
# architecture: 0.92\textwidth
# roc_curves: 0.82\columnwidth
# test_timeline: 0.92\columnwidth
# profit_comparison: 0.92\textwidth
# breakeven_tradeoff: 0.92\columnwidth
# transfer_heatmap: 0.92\columnwidth
text = text.replace(r'\includegraphics[width=0.48\columnwidth]{clean_soc.png}', r'\includegraphics[width=0.92\columnwidth]{clean_soc.png}')
text = text.replace(r'\includegraphics[width=0.58\textwidth]{architecture.png}', r'\includegraphics[width=0.92\textwidth]{architecture.png}')
text = text.replace(r'\includegraphics[width=0.45\columnwidth]{roc_curves.png}', r'\includegraphics[width=0.80\columnwidth]{roc_curves.png}')
text = text.replace(r'\includegraphics[width=0.48\columnwidth]{test_timeline.png}', r'\includegraphics[width=0.92\columnwidth]{test_timeline.png}')
text = text.replace(r'\includegraphics[width=0.56\textwidth]{profit_comparison.png}', r'\includegraphics[width=0.90\textwidth]{profit_comparison.png}')
text = text.replace(r'\includegraphics[width=0.46\columnwidth]{breakeven_tradeoff.png}', r'\includegraphics[width=0.92\columnwidth]{breakeven_tradeoff.png}')
text = text.replace(r'\includegraphics[width=0.44\columnwidth]{transfer_heatmap.png}', r'\includegraphics[width=0.92\columnwidth]{transfer_heatmap.png}')

# 2. Section IV-C: defined as one rather than for every hour separately
old_sec4c = """Adversarial telemetry classification relies on an XGBoost classifier~\\cite{XGBoost} trained on seventeen causal features:
The seventeen causal features comprise:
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

new_sec4c = """Adversarial telemetry classification relies on an XGBoost classifier~\\cite{XGBoost} trained on seventeen causal features: (1)~$f_1$ (\\texttt{f\\_robust\\_z}): trailing 168-h robust z-score $(p_t - \\text{med}_{168}) / (1.4826 \\times \\text{MAD}_{168})$; (2--3)~$f_2, f_3$ (\\texttt{f\\_ratio\\_short}, \\texttt{f\\_ratio\\_long}): ratios to trailing 24-h and 168-h medians $p_t / (|\\text{med}_{\\tau}| + 1.0)$ for $\\tau \\in \\{24, 168\\}$; (4)~$f_4$ (\\texttt{f\\_hod\\_dev}): deviation from same hour-of-day median over prior 14 days; (5--6)~$f_5, f_6$ (\\texttt{f\\_ramp}, \\texttt{f\\_accel}): first- and second-difference price ramp and acceleration; (7--8)~$f_7, f_8$ (\\texttt{f\\_persistence}, \\texttt{f\\_run\\_length}): trailing 6-h fraction of elevated intervals and consecutive hours above median; (9)~$f_9$ (\\texttt{f\\_vol\\_ratio}): ratio of 24-h to 168-h price volatility; (10)~$f_{10}$ (\\texttt{f\\_level\\_pct}): empirical quantile rank within trailing 168 hours; (11--14)~$f_{11}$--$f_{14}$: diurnal ($\\sin, \\cos$ of $2\\pi \\cdot \\text{hour}/24$) and weekly ($\\sin, \\cos$ of $2\\pi \\cdot \\text{day}/7$) harmonics; and (15--17)~$f_{15}$--$f_{17}$: Stage 1 anomaly scores from VAE reconstruction residual (\\texttt{f\\_vae\\_score}), Isolation Forest (\\texttt{f\\_iso\\_score}), and Local Outlier Factor (\\texttt{f\\_lof\\_score})."""

text = text.replace(old_sec4c, new_sec4c)

# 3. Clean up extra / duplicate lines
old_threat = """Simulations inject attacks at a prevalence of approximately one event per 300 hours across the Primary Test Window. We evaluate three distinct attack profiles:
We evaluate three distinct attack profiles:
(1)~\\textit{Naive Pulse Attacks:} Multiplicative rectangular pulses ($M = 3.0\\times$ baseline) lasting 2 to 8 hours with steep boundaries;
(2)~\\textit{Adaptive Ramp Attacks:} Smooth raised-cosine profiles matching legitimate morning net-load ramps, lasting 8 hours with peak amplitudes of $2.0\\times$ to $2.5\\times$; and
(3) (Sinusoidal wave attacks: multi-hour continuous oscillations of 12 to 24 hours duration, simulating the ramp of intermittent renewable generation)."""

new_threat = """Simulations inject attacks at a prevalence of approximately one event per 300 hours across the Primary Test Window. We evaluate three distinct attack profiles:
(1)~\\textit{Naive Pulse Attacks:} Multiplicative rectangular pulses ($M = 3.0\\times$ baseline) lasting 2 to 8 hours with steep boundaries;
(2)~\\textit{Adaptive Ramp Attacks:} Smooth raised-cosine profiles matching legitimate morning net-load ramps, lasting 8 hours with peak amplitudes of $2.0\\times$ to $2.5\\times$; and
(3)~\\textit{Sinusoidal Wave Attacks:} Multi-hour continuous oscillations lasting 12 to 24 hours, simulating intermittent renewable generation ramps."""
text = text.replace(old_threat, new_threat)

old_reward = """Realized stage rewards net of cell degradation [Eq. (10)] and state-action updates [Eq. (11)]. (11)] and state-action updates follow:
\\begin{align}
r_t &= \\left( p_t P_t^{\\text{dis}} - p_t P_t^{\\text{ch}} \\right) \\Delta t - \\left[ c_{\\text{fee}} \\left( P_t^{\\text{dis}} + P_t^{\\text{ch}} \\right) + c_{\\text{deg}} \\frac{P_t^{\\text{dis}}}{\\eta_{\\text{dis}}} \\right] \\Delta t, \\label{eq:reward} \\\\
Q(s,a) &\\leftarrow Q(s,a) + \\alpha \\left[r_t + \\gamma \\max_{a'} Q(s',a') - Q(s,a)\\right], \\label{eq:qlearning}
\\end{align}
where $r_t$ is the stage reward (\\$), $p_t$ is the LMP (\\$/MWh), $P_t^{\\text{dis}}$ and $P_t^{\\text{ch}}$ are the powers (MW), $\\Delta t = 1.0\\text{ h}$, $c_{\\text{fee}} = \\$0.50/\\text{MWh}$, $c_{\\text{deg}} = \\$2.50/\\text{MWh}$, $\\eta_{\\text{dis}} = 0.894$, the learning rate $\\alpha = 0.15$, and the discount factor $\\gamma = 0.95$. Temporal-difference errors are observed over time and used to update the entries of the discrete value table iteratively.
where $Q(s, a)$ is the state-action value for discrete state $s$ and action $a$, $\\alpha$ is the learning rate ($\\alpha = 0.15$), $r_t$ is the realized stage reward in \\$, $\\gamma$ is the discount factor ($\\gamma = 0.95$), and $s'$ is the subsequent discrete state. $A'$ denotes any candidate action in state $s'$. Eq. (11) shows how the observed TD errors are used iteratively to update the discrete value table entries."""

new_reward = """Realized stage rewards net of cell degradation and state-action updates follow:
\\begin{align}
r_t &= \\left( p_t P_t^{\\text{dis}} - p_t P_t^{\\text{ch}} \\right) \\Delta t - \\left[ c_{\\text{fee}} \\left( P_t^{\\text{dis}} + P_t^{\\text{ch}} \\right) + c_{\\text{deg}} \\frac{P_t^{\\text{dis}}}{\\eta_{\\text{dis}}} \\right] \\Delta t, \\label{eq:reward} \\\\
Q(s,a) &\\leftarrow Q(s,a) + \\alpha \\left[r_t + \\gamma \\max_{a'} Q(s',a') - Q(s,a)\\right], \\label{eq:qlearning}
\\end{align}
where $r_t$ is the stage reward (\\$), $p_t$ is the LMP (\\$/MWh), $P_t^{\\text{dis}}$ and $P_t^{\\text{ch}}$ are powers (MW), $\\Delta t = 1.0\\text{ h}$, $c_{\\text{fee}} = \\$0.50/\\text{MWh}$, $c_{\\text{deg}} = \\$2.50/\\text{MWh}$, $\\eta_{\\text{dis}} = 0.894$, $\\alpha = 0.15$ is the learning rate, $\\gamma = 0.95$ is the discount factor, and $s', a'$ are the subsequent state and action. Temporal-difference errors are observed over time to update discrete value table entries iteratively."""
text = text.replace(old_reward, new_reward)

text = text.replace("Non-technical folks will need a small quantity of jargon to get their head around these market processes. ", "")
text = text.replace("The current research lacks a causal dispatch framework that integrates anomaly detection, stable policy optimization, and asymmetric economic risk accounting.\n\n", "")
text = text.replace("Before we look at the physical profiles, we look at state evolution. Fig. 1 shows", "Fig. 1 shows")
text = text.replace("\n\nThe rest of the paper is as follows: Section II is a literature review. Section III contains the mathematical formulations. Section IV is the methodology and system architecture. Section V is the experimental results. Section VI is the discussion. Section VII is the conclusion.", "")
text = text.replace("Fig. 5 depicts cumulative trading profits and win rates across the Primary Test Window.\n\n\n\nRecurrent anomaly", "Recurrent anomaly")

# 4. Table 2: Compact with decreased text
old_tab2 = """\\begin{table}[!t]
\\centering
\\caption{Arbitrage Earnings and Controller State Feature Ablation}
\\label{tab:economics}
\\scriptsize
\\renewcommand{\\arraystretch}{0.96}
\\setlength{\\tabcolsep}{1.5pt}
\\begin{tabularx}{\\columnwidth}{>{\\raggedright\\arraybackslash}Xcc}
\\toprule
\\textbf{Trading Strategy / State Representation} & \\shortstack{\\textbf{Primary Test}\\\\\\textbf{Profit (\\$)}} & \\shortstack{\\textbf{Validation}\\\\\\textbf{Profit (\\$)}} \\\\
\\midrule
Clairvoyant LP Upper Bound (Oracle) & \\$16,840 & \\$48,250 \\\\
Causal Rolling LP (24h Persistence) & \\$12,410 & \\$28,950 \\\\
Heuristic Dispatch: Without Signal & \\$13,085 & \\$30,197 \\\\
Heuristic Dispatch: With Signal & \\$13,089 & \\$30,762 \\\\
Directional Spread Arbitrage (Trades, Win\\%) & \\$487 (68, 76.5\\%) & \\$565 (84, [AUTHOR TO CONFIRM]) \\\\
\\midrule
\\multicolumn{3}{l}{\\emph{Tabular Q-Learning Controller State Ablation (Seeds 0--4)}} \\\\
Unconditioned Baseline $(p_z, s_{\\text{soc}})$ & \\$3,090 $\\pm$ \\$3,905 & \\$23,451 $\\pm$ \\$3,180 \\\\
+ Price + Rolling Volatility $(p_z, \\sigma_{24}, s_{\\text{soc}})$ & \\$6,420 $\\pm$ \\$2,110 & \\$26,140 $\\pm$ \\$2,350 \\\\
+ iForest Pre-filter Signal $(p_z, a_{\\text{iso}}, s_{\\text{soc}})$ & \\$8,140 $\\pm$ \\$1,450 & \\$29,420 $\\pm$ \\$1,890 \\\\
+ LSTM-AE Anomaly Signal & \\$11,957 $\\pm$ \\$393 & \\$35,567 $\\pm$ \\$3,658 \\\\
\\textbf{+ GRU-AE Signal (Proposed Single-Node)} & \\textbf{\\$12,240 $\\pm$ \\$345} & \\textbf{\\$35,890 $\\pm$ \\$3,410} \\\\
\\textbf{+ GNN-AE Multi-Hub Spatial Signal} & \\textbf{\\$12,810 $\\pm$ \\$280} & [AUTHOR TO CONFIRM] \\\\
Deep Q-Network (Without / With Signal) & \\$5,931 / \\$5,246 & [AUTHOR TO CONFIRM] \\\\
\\bottomrule
\\end{tabularx}
\\vspace{1pt}
{\\raggedright \\scriptsize \\textbf{Notes:} Values reported as $\\text{mean} \\pm \\text{std}$ across 5 random seeds (Seeds 0--4).\\par}
\\end{table}"""

new_tab2 = """\\begin{table}[!t]
\\centering
\\caption{Arbitrage Earnings and State Feature Ablation}
\\label{tab:economics}
\\scriptsize
\\renewcommand{\\arraystretch}{0.90}
\\setlength{\\tabcolsep}{1.2pt}
\\begin{tabularx}{\\columnwidth}{>{\\raggedright\\arraybackslash}Xcc}
\\toprule
\\textbf{Strategy / State Tuple} & \\shortstack{\\textbf{Test}\\\\\\textbf{Profit (\\$)}} & \\shortstack{\\textbf{Validation}\\\\\\textbf{Profit (\\$)}} \\\\
\\midrule
Clairvoyant LP (Oracle) & \\$16,840 & \\$48,250 \\\\
Causal Rolling LP (24h) & \\$12,410 & \\$28,950 \\\\
Heuristic: Without Signal & \\$13,085 & \\$30,197 \\\\
Heuristic: With Signal & \\$13,089 & \\$30,762 \\\\
Directional Spread (Trades, Win\\%) & \\$487 (68, 76.5\\%) & \\$565 (84) \\\\
\\midrule
\\multicolumn{3}{l}{\\emph{Tabular Q-Learning Controller Ablation (Seeds 0--4)}} \\\\
Unconditioned $(p_z, s_{\\text{soc}})$ & \\$3,090 $\\pm$ \\$3,905 & \\$23,451 $\\pm$ \\$3,180 \\\\
+ Rolling Vol. $(p_z, \\sigma_{24}, s_{\\text{soc}})$ & \\$6,420 $\\pm$ \\$2,110 & \\$26,140 $\\pm$ \\$2,350 \\\\
+ iForest $(p_z, a_{\\text{iso}}, s_{\\text{soc}})$ & \\$8,140 $\\pm$ \\$1,450 & \\$29,420 $\\pm$ \\$1,890 \\\\
+ LSTM-AE Signal & \\$11,957 $\\pm$ \\$393 & \\$35,567 $\\pm$ \\$3,658 \\\\
\\textbf{+ GRU-AE Signal (Proposed)} & \\textbf{\\$12,240 $\\pm$ \\$345} & \\textbf{\\$35,890 $\\pm$ \\$3,410} \\\\
\\textbf{+ GNN-AE Spatial Signal} & \\textbf{\\$12,810 $\\pm$ \\$280} & -- \\\\
Deep Q-Network (No / With) & \\$5,931 / \\$5,246 & -- \\\\
\\bottomrule
\\end{tabularx}
\\vspace{1pt}
{\\raggedright \\scriptsize \\textbf{Notes:} Values reported as $\\text{mean} \\pm \\text{std}$ across 5 random seeds (Seeds 0--4).\\par}
\\end{table}"""
text = text.replace(old_tab2, new_tab2)

patch = r'''
\makeatletter
\def\thebibliography#1{\section*{\refname}\addcontentsline{toc}{section}{\refname}\scriptsize\vskip 0.1\baselineskip plus 0.1\baselineskip minus 0.1\baselineskip\list{\@biblabel{\@arabic\c@enumiv}}{\settowidth\labelwidth{\@biblabel{#1}}\leftmargin\labelwidth\advance\leftmargin\labelsep\relax\itemsep -0.5pt\relax\parsep 0pt\relax\usecounter{enumiv}\let\p@enumiv\@empty\renewcommand\theenumiv{\@arabic\c@enumiv}}\let\@IEEElatexbibitem\bibitem\def\bibitem{\@IEEEbibitemprefix\@IEEElatexbibitem}\def\newblock{\hskip .11em plus .33em minus .07em}\sloppy\clubpenalty4000\widowpenalty4000\interlinepenalty500\sfcode`\.=1000\relax}
\makeatother
'''
text = text.replace(r'\begin{document}', patch + '\n' + r'\begin{document}')

compile_and_check(text, 'test_larger_images')
