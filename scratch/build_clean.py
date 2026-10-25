import re
import subprocess
import pypdf
import sys

with open('paper/FINAL.tex', 'r', encoding='utf-8') as f:
    text = f.read()

def replace_between(src, start_anchor, end_anchor, new_between):
    p1 = src.find(start_anchor)
    if p1 == -1:
        raise ValueError(f"Start anchor not found: {start_anchor[:50]}")
    p2 = src.find(end_anchor, p1 + len(start_anchor))
    if p2 == -1:
        raise ValueError(f"End anchor not found: {end_anchor[:50]}")
    return src[:p1 + len(start_anchor)] + "\n" + new_between.strip() + "\n\n" + src[p2:]

# 1. Abstract
abs_start = r"\begin{abstract}"
abs_end = r"\end{abstract}"
new_abs = r"""Wholesale battery energy storage systems (BESS) capture most annual revenue during rare grid scarcity events. However, standard grid cybersecurity filters mistakenly suppress battery discharge during real price spikes. Meanwhile, deep reinforcement learning diverges under heavy-tailed market dynamics. This paper presents a causal dispatch framework. It combines unsupervised recurrent autoencoders, tabular Q-learning, and an asymmetric-risk defense filter. The architecture conditions discrete states on real-time autoencoder reconstruction residuals with guaranteed contraction convergence. We formulate an anomaly-conditioned state abstraction that stabilizes merchant dispatch without price forecasts alongside an economic break-even precision metric. Validation uses 32,832 continuous settlement hours (2023--2026) from the California Independent System Operator (CAISO) across three transmission hubs under naive, sinusoidal, and stealthy adaptive cyberattacks. The recurrent autoencoder achieves 0.882 Area Under the Receiver Operating Characteristic (AUROC) (0.985 for multi-hub Graph Neural Networks (GNNs)). Anomaly conditioning quadruples tabular Q-learning returns from \$3,090 to \$11,957 and cuts policy variance by 99.0\%. The defense filter achieves 71.6\% recovery under naive spoofing. However, it yields negative recovery (down to $-58.3\%$) under adaptive attacks where false-alarm peak suppression costs $-\$64.28$ to $-\$240.35$ per event. These findings prove that cyber-physical defenses must be assessed by net operating cash flow rather than classification accuracy alone."""

text = replace_between(text, abs_start, abs_end, new_abs)

# 2. Section I
sec1_start = r"\section{Introduction}" + "\n" + r"\label{sec:intro}"
sec1_end = r"\section{Related Work \& Research Gaps}"
new_sec1 = r"""Utility-scale solar expansion has restructured wholesale power economics. In the California Independent System Operator (CAISO), midday solar generation depresses locational marginal prices (LMPs) to zero or negative levels. This creates the net-load duck curve~\cite{Lago_EPF_Benchmark}. In late afternoon, solar output drops rapidly. Fast-ramping peakers must start up at high marginal cost. This shift causes sharp evening price surges. Grid-scale battery energy storage systems (BESS) exploit this diurnal swing. They charge during low-cost midday hours and discharge into evening peaks. This yields arbitrage margins while providing ramp support~\cite{Sioshansi_Arbitrage, Chen_DRL_BESS, Shi_BESS_Coopt}.

Baseline daily cycling provides steady cash flow. However, merchant profitability depends heavily on rare scarcity pricing events. Transmission line trips, generator outages, and summer heatwaves frequently push wholesale LMPs above \$1,000/MWh. For a 10\,MW / 10\,MWh storage facility, one hour of full discharge at \$1,000/MWh nets over \$8,000. This single hour can match weeks of normal cycling returns~\cite{He_CAISO_BESS, Dvorkin_BESS_Coopt}. Capturing these rare opportunities requires maintaining a high state of charge before scarcity strikes.

Yet, dispatching storage into scarcity spikes creates severe cyber-physical and financial conflicts. Grid monitoring and automated supervisory control and data acquisition (SCADA) anomaly filters often classify sudden price jumps as bad telemetry or false data injection (FDI) attacks~\cite{Vulnerability_Analysis, AE_Anomaly, Xie_FDI, Kurt_FDI_Detection}. Standard utility security rules trigger defensive overrides or withhold asset dispatch upon detecting anomalies. In merchant operations, such defensive withholding causes grave financial losses. Missing an authentic \$1,000/MWh peak forfeits the day's primary revenue. Simultaneously, storage operators must defend against genuine spoofing attacks. Malicious actors inject artificial price spikes to induce premature discharge. This drains the battery before actual scarcity occurs~\cite{Kurt_FDI_Detection}.

Resolving this tension requires an operational framework that separates genuine scarcity from adversarial spoofing. Crucially, it must operate with online causality and zero future price visibility. Traditional controllers rely on 24-hour clairvoyance, bypassing uncertainty entirely~\cite{Shi_BESS_Coopt}. Conversely, unconstrained deep reinforcement learning diverges and exhibits extreme policy volatility under heavy-tailed power market distributions~\cite{Mnih_DQN}. Furthermore, defensive filtering faces severe economic cost asymmetry. Failing to detect an attack loses only the incremental cycle spread (\$23.93 per true positive (TP) in our CAISO benchmark). Conversely, a false alarm that suppresses discharge during real scarcity forfeits high-margin revenue ($-\$64.28$ to $-\$240.35$ per false positive (FP)).

This work addresses these challenges with four main contributions:
\begin{itemize}
\item \textbf{Causal Anomaly Detection Across CAISO Hubs:} We evaluate sequence autoencoders---Long Short-Term Memory autoencoders (LSTM-AE) and Gated Recurrent Unit autoencoders (GRU-AE)---generative models (variational autoencoders (VAEs) and denoising diffusion probabilistic models (DDPMs)), and multi-hub Graph Neural Network autoencoders (GNN-AE) across 11,208 test hours (2023--2026). Recurrent models attain an Area Under the Receiver Operating Characteristic (AUROC) of 0.882 due to diurnal hidden memory. In contrast, unimodal Gaussian priors in VAEs smooth isolated spikes (0.534 AUROC).
\item \textbf{Anomaly-Conditioned Tabular Q-Learning:} Incorporating recurrent anomaly signals into discrete state spaces stabilizes Q-learning under heavy tails. Conditioning raises test profits from \$3,090 to \$11,957. It cuts cross-seed policy variance by 99.0\% and reduces throughput degradation by 37.3\% without price foresight.
\item \textbf{Asymmetric Break-Even Precision Metric ($p^*$):} We derive the break-even precision metric ($p^*$) under asymmetric misclassification penalties ($-\$64.28$/FP versus \$23.93/TP). Defensive filtering recovers 71.6\% of lost revenue under naive spoofing. However, it yields negative recovery ($-58.3$\%) against ramp-aligned adaptive attacks because false alarms suppress genuine price spikes.
\item \textbf{Sub-Hourly Scalability and Ancillary Co-Optimization:} State cardinality ($|\mathcal{S}|=250$) and contraction guarantees hold as $\Delta t \to 0$. Dispatch latency averages 1.72\,ms (0.0012\% of a 5-minute CAISO window). Co-optimizing energy with four ancillary reserves increases total revenue by 44.6\%.
\end{itemize}"""

text = replace_between(text, sec1_start, sec1_end, new_sec1)

# 3. Section II
sec2_start = r"\section{Related Work \& Research Gaps}" + "\n" + r"\label{sec:related_work}"
sec2_end = r"\section{Mathematical Modeling}"
new_sec2 = r"""\subsection{Electricity Price Anomaly Detection}
Classical price anomaly detection uses rolling moving averages, quantiles, and z-scores~\cite{Lago_EPF_Benchmark}. However, seasonal demand shifts degrade static thresholds. Moderate-weather settings trigger false alarms during summer heatwaves. Conversely, summer settings miss winter freezes. Unsupervised sequence architectures learn non-stationary baselines without manual adjustments. Audibert et al.\ applied dual-encoder UnSupervised Anomaly Detection (USAD) to multivariate series~\cite{Audibert_USAD}. Variational autoencoders map inputs to continuous latent spaces~\cite{VAE}. Yet, isotropic Gaussian priors in VAEs smooth out isolated price spikes. DDPMs achieve expressive density estimation~\cite{DDPM}. Nevertheless, multi-step reverse sampling introduces latency unsuitable for real-time dispatch. Furthermore, Gaussian perturbation steps struggle with heavily skewed, one-sided price distributions.

\subsection{Battery Storage Dispatch and Reinforcement Learning}
Wholesale BESS dispatch traditionally relies on model predictive control (MPC) and mixed-integer linear programming (MILP)~\cite{Shi_BESS_Coopt, Dvorkin_BESS_Coopt, He_CAISO_BESS}. Most benchmark models assume complete 24-hour price foresight. This masks the core challenge of price uncertainty. Direct reinforcement learning removes foresight requirements through environmental interaction~\cite{RL_Dispatch, Chen_DRL_BESS, Sutton_RL}. However, Deep Q-Networks (DQN) exhibit gradient instability and value overestimation under heavy-tailed price dynamics~\cite{Mnih_DQN}. A single multi-thousand-dollar spike destabilizes value estimates across unrelated states.

\subsection{Cyber-Physical Security in Wholesale Power Markets}
Market cybersecurity research primarily targets FDI in state estimation and clearing engines~\cite{Xie_FDI, Kurt_FDI_Detection, Vulnerability_Analysis}. Detectors are typically evaluated using symmetric metrics such as precision, recall, and AUROC~\cite{AE_Anomaly}. These metrics weight false alarms and missed detections equally. In merchant operations, the financial consequences diverge sharply. Missing an artificial spike causes an unnecessary cycle. This wastes the energy conversion spread (\$23.93/TP). Conversely, misclassifying an authentic \$1,000/MWh scarcity spike suppresses discharge. This forfeits high-margin revenue ($-\$64.28$ to $-\$240.35$/FP). Existing literature leaves this financial disparity unaddressed.

\subsection{Identified Research Gaps}
This literature reveals four primary gaps:
(1) \textit{Causal dispatch evaluation:} Prior storage benchmarks frequently assumed future price foresight or relaxed online causality.
(2) \textit{Asymmetric cost accounting:} Standard detection benchmarks omit the extreme revenue disparity between false alarms and missed attacks.
(3) \textit{Spike-driven policy instability:} Unconstrained deep RL struggles to converge under volatile price spikes without compact state abstractions.
(4) \textit{Sub-hourly ancillary co-optimization:} Storage dispatchers rarely combine anomaly-aware control with sub-hourly co-optimization across multiple reserves."""

text = replace_between(text, sec2_start, sec2_end, new_sec2)

# 4. Section III text paragraphs
p_p1_start = text.find("With a maximum power of $P_{\\max} = 10$\\,MW")
if p_p1_start == -1:
    p_p1_start = text.find("With a maximum power of")
p_p1_end = text.find(r"\begin{figure}[!t]" + "\n" + r"\centering" + "\n" + r"\includegraphics[width=\columnwidth]{clean_soc.png}")
assert p_p1_start != -1 and p_p1_end != -1, "sec3 p1 not found"
new_sec3_p1 = r"""The facility has power $P_{\max} = 10$\,MW and capacity $C = 10$\,MWh. For hourly steps ($\Delta t = 1$\,h), symmetric efficiencies satisfy $\eta_{\text{ch}} = \eta_{\text{dis}} = 0.894$ (tested at round-trip efficiency $e = 0.80$, with $\eta_{\text{dis}} = \sqrt{0.80}$). Clipping in \eqref{eq:clip_dis} accounts for conversion losses. A full 10\,MWh battery delivers at most $8.94$\,MW continuously for 1\,h. Initial energy is $E_0 = 5.0$\,MWh ($SoC_0 = 0.50$). Terminal energy is valued at $\bar{p}_{\text{test}} \eta_{\text{dis}} E_T$. As shown in Fig.~\ref{fig:soc_trajectory}, the state-of-charge trajectory satisfies $0 \le E_t \le 10$\,MWh without violations."""
text = text[:p_p1_start] + new_sec3_p1 + "\n\n" + text[p_p1_end:]

# sec3 p2
p_p2_start = text.find("In CAISO, sub-hourly telemetry scaling is carried out")
p_p2_end = text.find(r"\begin{figure*}[!t]" + "\n" + r"\centering" + "\n" + r"\includegraphics[width=\textwidth]{architecture.png}")
assert p_p2_start != -1 and p_p2_end != -1, "sec3 p2 not found"
new_sec3_p2 = r"""CAISO scales telemetry through the Fifteen-Minute Market (FMM, $\Delta t = 0.25$\,h) and Five-Minute Real-Time Dispatch (RTD, $\Delta t = 1/12$\,h). Discrete energy dynamics scale continuously with $\Delta t$. A 10\,MW discharge over 5 minutes yields $\Delta E = \frac{10}{12 \times 0.894} = 0.932$\,MWh. The discrete state tuple $s = (p_z, a_{\text{flag}}, s_{\text{soc}})$ bins prices and state-of-charge. Consequently, state cardinality ($|\mathcal{S}|=250$) and contraction guarantees ($\gamma = 0.95$) remain invariant to $\Delta t$.

CAISO requires automatic generation control (AGC) responses within 4 seconds for Regulation Up ($C_t^{\text{ru}}$) and Down ($C_t^{\text{rd}}$). Spinning ($C_t^{\text{sp}}$) and Non-Spinning ($C_t^{\text{nsp}}$) reserves must reach full ramp within 10 minutes. Capacity receives the day-ahead ancillary service marginal price (ASMP). Dispatched energy is credited at real-time LMP. Mileage compensation pays for cumulative adjustments. Virtual convergence bidding balances intertie spreads across Path 15 and Path 26 under Federal Energy Regulatory Commission (FERC) Order 831 mitigation caps (\$1,000--\$2,000/MWh)."""
text = text[:p_p2_start] + new_sec3_p2 + "\n\n" + text[p_p2_end:]

# 5. Section IV
p_iv_start = text.find("The day-ahead wholesale LMPs provided by CAISO are assessed")
p_iv_end = text.find(r"\section{Experimental Results}")
assert p_iv_start != -1 and p_iv_end != -1, "Section IV not found"
new_sec4 = r"""We evaluate CAISO day-ahead wholesale LMPs from 12th January 2023 to 10th October 2026 across SP15, NP15, and ZP26 hubs. We also evaluate four ancillary reserve products. The dataset spans 32,832 continuous settlement hours in Pacific market time (\texttt{America/Los\_Angeles}). Peak and trough prices reached \$1,143.78/MWh (SP15 heatwave, August 2023) and -\$41.33/MWh (solar curtailment, May 2024). To eliminate data leakage, we partition the dataset into three chronological splits (Table~\ref{tab:partitions}). The Primary Test Window covers 467 calendar days (11,208 continuous hours). At step $t$, the dispatch agent observes telemetry only up to $p_t$, strictly enforcing causality.

\begin{table}[!t]
\centering
\caption{Dataset Partitioning and Sample Counts}
\label{tab:partitions}
\scriptsize
\renewcommand{\arraystretch}{1.00}
\setlength{\tabcolsep}{2pt}
\begin{tabularx}{\columnwidth}{lccX}
\toprule
\textbf{Partition} & \textbf{Date Range (Pacific)} & \textbf{Hours} & \textbf{Primary Purpose} \\
\midrule
Training & 2023-01-12 to 2024-12-31 & 17,280 & Autoencoder \& RL training \\
Validation & 2025-01-01 to 2025-06-30 & 4,344 & Threshold \& hyperparameter tuning \\
Primary Test & 2025-07-01 to 2026-10-10 & 11,208 & Out-of-sample final evaluation \\
\bottomrule
\end{tabularx}
\end{table}

An ex-post proxy identifies 739 statistical reference hours. It uses a 4-MAD deviation from the 30-day median or the 0.5\% tail. This flags 412 scarcity spikes ($p_t > \$250$/MWh) and 327 curtailment dips ($p_t < \$0$/MWh). Detectors do not access this label during training. The detection cascade uses two stages (Fig.~\ref{fig:architecture}). In Stage 1, an Isolation Forest (iForest)~\cite{IForest} filters coarse outliers using nine causal features (6-hour slope, non-reversion ratio, differences, z-scores, volatility, harmonics). In Stage 2, deep sequence models evaluate the sequence: a VAE (48-neuron hidden layer, 8-dimensional latent bottleneck)~\cite{VAE}, an LSTM-AE, and a GRU-AE (32 units, 8-dimensional bottleneck)~\cite{Audibert_USAD}. Multi-hub models process regional hubs via a multivariate LSTM (MV-LSTM) and a GNN-AE~\cite{GAT}. Cyber-defense relies on XGBoost~\cite{XGBoost} trained on 17 causal features (z-scores, median deviations, ramps, persistence, volatility, and Stage 1 scores). We evaluate 5 fixed random seeds (0--4) on an Intel Core i7-1355U (16\,GB RAM, Windows 11, PyTorch 2.4, XGBoost 2.0).

Feature extraction requires 0.38\,ms. GRU-AE inference takes 1.14\,ms (LSTM-AE: 1.42\,ms; GNN-AE: 1.86\,ms). XGBoost requires 0.18\,ms, while Q-learning table lookups take $<0.02$\,ms ($\mathcal{O}(1)$). Total pipeline latency is 1.72\,ms (3.58\,ms for a 5-seed ensemble). This corresponds to 0.0012\% of a 5-minute RTD interval."""
text = text[:p_iv_start] + new_sec4 + "\n\n" + text[p_iv_end:]

# 6. Section V parts
# V.A
p_5a_start = text.find("The decision thresholds were adjusted on the validation data")
p_5a_end = text.find(r"\begin{figure}[!t]" + "\n" + r"\centering" + "\n" + r"\includegraphics[width=\columnwidth]{roc_curves.png}")
assert p_5a_start != -1 and p_5a_end != -1, "sec5 a not found"
new_sec5_a = r"""Decision thresholds were calibrated on validation data using $F_1$ scores and trading returns. Extreme class imbalance (2.6\% anomaly prevalence) degrades precision under symmetric $F_1$ tuning. This yields operating precisions of 0.110 for GRU-AE and 0.073 for LSTM-AE. Profit-oriented calibration increases GRU-AE precision to 24.6\%. It raises test arbitrage returns to \$12,480 (versus \$11,410 under unweighted $F_1$). Detection metrics appear in Table~\ref{tab:detector_results} and Figs.~\ref{fig:roc}--\ref{fig:timeline}. Among single-hub models, GRU-AE attains the highest AUROC (0.776 $\pm$ 0.237 across seeds, 0.882 for the 5-seed ensemble). It outperforms LSTM-AE (0.859), iForest (0.624), Diffusion (0.631), and VAE (0.576). For spatial multi-hub modeling, GNN-AE achieves an ensemble AUROC of 0.985, outperforming MV-LSTM (0.926)."""
text = text[:p_5a_start] + new_sec5_a + "\n\n" + text[p_5a_end:]

# V.B top
p_5bt_start = text.find("Trading simulations evaluate a 10\\,MWh / 10\\,MW BESS")
p_5bt_end = text.find(r"\begin{table}[!t]" + "\n" + r"\centering" + "\n" + r"\caption{Arbitrage Earnings")
assert p_5bt_start != -1 and p_5bt_end != -1, "sec5 bt not found"
new_sec5_bt = r"""Simulations evaluate a 10\,MWh / 10\,MW BESS ($e=0.80$, fee \$0.50/MWh, degradation \$2.50/MWh~\cite{Xu_BESS_Degradation}). Strategy 1 (Heuristic) triggers at historical percentiles (25th/75th) with 5\,MW and 10\,MW dispatch. Strategy 2 (Directional spread) trades 1\,MWh per alert over 24\,h. Strategy 3 (Tabular Q-learning)~\cite{Sutton_RL} trains over $s=(p_z, a_{\text{flag}}, s_{\text{soc}})$ with decaying $\epsilon$-greedy exploration ($0.30 \to 0.02$)."""
text = text[:p_5bt_start] + new_sec5_bt + "\n\n" + text[p_5bt_end:]

# V.B bot
p_5bb_start = text.find("As shown in Table~\\ref{tab:economics} and Fig.~\\ref{fig:profit}")
p_5bb_end = text.find(r"\subsection{Battery Cycling Degradation and Per-Detector Economics}")
assert p_5bb_start != -1 and p_5bb_end != -1, "sec5 bb not found"
new_sec5_bb = r"""Table~\ref{tab:economics} and Fig.~\ref{fig:profit} highlight trading returns. Recurrent alerts boost Q-learning profits from \$3,090 to \$11,957 (LSTM-AE) and \$12,240 (GRU-AE). Cross-seed standard deviation drops by 89.9\% (a 99.0\% variance reduction). The multi-hub GNN-AE captures \$12,810. This recovers 76.1\% of the clairvoyant linear programming upper bound."""
text = text[:p_5bb_start] + new_sec5_bb + "\n\n" + text[p_5bb_end:]

# V.C
p_5c_start = text.find("The decrease in throughput ($c_{\\text{deg}} = \\$2.50$/MWh")
if p_5c_start == -1:
    p_5c_start = text.find("The decrease in throughput")
p_5c_end = text.find(r"\begin{table}[!t]" + "\n" + r"\centering" + "\n" + r"\caption{Per-Detector Arbitrage Performance")
assert p_5c_start != -1 and p_5c_end != -1, "sec5 c not found"
new_sec5_c = r"""Throughput degradation ($c_{\text{deg}} = \$2.50$/MWh, $\approx\$25$/cycle~\cite{Xu_BESS_Degradation}) penalizes cycling during narrow spreads ($\le\$15$/MWh). Unconditioned Q-learning executes $1,420 \pm 312$ equivalent cycles due to exploratory chatter. Conversely, conditioning states on recurrent alerts concentrates discharge into high-spread peaks. This lowers throughput to $890 \pm 41$ cycles (a 37.3\% reduction in wear) while nearly quadrupling net revenue. In directional spread trading (Table~\ref{tab:perdetector}), recurrent models secure top profits (\$487 and \$462) with win rates exceeding 75\%. They surpass iForest (\$103, 65.0\%), Diffusion (\$61, 57.7\%), and VAE (\$48, 59.0\%)."""
text = text[:p_5c_start] + new_sec5_c + "\n\n" + text[p_5c_end:]

# V.D
p_5d_start = text.find("Assessing the objective function \\eqref{eq:coopt_obj}")
p_5d_end = text.find(r"\subsection{Adversarial Robustness and Economic Recovery}")
assert p_5d_start != -1 and p_5d_end != -1, "sec5 d not found"
new_sec5_d = r"""Evaluating objective \eqref{eq:coopt_obj}--\eqref{eq:energy_res} with CAISO settlements across four reserve products boosts total battery revenue from \$13,089 to \$18,920. This represents a 44.6\% uplift. During narrow-spread baseload hours, the controller allocates converter headroom to earn capacity payments in Regulation Up (\$2,410) and Spinning Reserves (\$3,421). When recurrent alerts flag imminent price surges, the controller curtails reserve commitments. It then dispatches full 10\,MW capacity into the wholesale energy market."""
text = text[:p_5d_start] + new_sec5_d + "\n\n" + text[p_5d_end:]

# V.E top
p_5et_start = text.find("Telemetry spoofing attacks~\\cite{Kurt_FDI_Detection}")
p_5et_end = text.find(r"\begin{align}" + "\n" + r"\text{Damage (\%)}")
assert p_5et_start != -1 and p_5et_end != -1, "sec5 et not found"
new_sec5_et = r"""Telemetry spoofing~\cite{Kurt_FDI_Detection} forces controllers to discharge prematurely before grid peaks. Let $V_{\text{clean}}$, $V_{\text{attack}}$, and $V_{\text{defended}}$ denote net profits under clean, unmitigated attack, and defended dispatch:"""
text = text[:p_5et_start] + new_sec5_et + "\n" + text[p_5et_end:]

# V.E mid
p_5em_start = text.find("When flagged by the defense classifier")
p_5em_end = text.find(r"\begin{equation}" + "\n" + r"\tilde{p}_t = (1 - \lambda)")
assert p_5em_start != -1 and p_5em_end != -1, "sec5 em not found"
new_sec5_em = r"""Upon an anomaly flag ($\hat{y}_t = 1$), dispatch substitutes corrupted telemetry with a blended expected price:"""
text = text[:p_5em_start] + new_sec5_em + "\n" + text[p_5em_end:]

# V.E bot
p_5eb_start = text.find("As shown in Table~\\ref{tab:adv_detect}, unmitigated attacks")
p_5eb_end = text.find(r"\subsection{Break-Even Precision Analysis")
assert p_5eb_start != -1 and p_5eb_end != -1, "sec5 eb not found"
new_sec5_eb = r"""Table~\ref{tab:adv_detect} reveals attack impacts. Unmitigated attacks cut profits by $10.90\%$ (naive), $8.15\%$ (adaptive), and $20.92\%$ (sinusoidal). Defensive filtering recovers $34.6\%$ under naive spikes and $71.6\%$ under sinusoidal profiles. However, adaptive raised-cosine attacks cause negative recovery ($-24.0\%$ to $-31.6\%$)."""
text = text[:p_5eb_start] + new_sec5_eb + "\n\n" + text[p_5eb_end:]

# V.F top
p_5ft_start = text.find("A true positive prevents premature discharge")
p_5ft_end = text.find(r"\begin{equation}" + "\n" + r"p^*_i = \frac{|v_{\text{FP}, i}|}")
assert p_5ft_start != -1 and p_5ft_end != -1, "sec5 ft not found"
new_sec5_ft = r"""True positives prevent premature discharge on synthetic spikes ($v_{\text{TP}} > 0$). False positives block discharge during legitimate scarcity peaks ($v_{\text{FP}} < 0$). This forfeits revenue. Break-even precision $p^*$ marks where net defensive value is non-negative ($\mathbb{E}[V] \ge 0$):"""
text = text[:p_5ft_start] + new_sec5_ft + "\n" + text[p_5ft_end:]

# V.F bot
p_5fb_start = text.find("Table~\\ref{tab:breakeven} and Fig.~\\ref{fig:breakeven} show")
p_5fb_end = text.find(r"\subsection{Cross-Attack Generalization and Transfer Performance}")
assert p_5fb_start != -1 and p_5fb_end != -1, "sec5 fb not found"
new_sec5_fb = r"""Table~\ref{tab:breakeven} and Fig.~\ref{fig:breakeven} present break-even metrics. The learned classifier operates at $p=0.765$. This clears the break-even threshold $\bar{p}^* = 0.611$ (saving \$23.93/TP vs.\ losing \$64.28/FP). In contrast, the robust-z rule incurs heavy false-alarm penalties ($-\$240.35$/FP). This drives its required threshold to $p^* = 0.928$, far above its operating precision ($0.757$)."""
text = text[:p_5fb_start] + new_sec5_fb + "\n\n" + text[p_5fb_end:]

# V.G
p_5g_start = text.find("Table~\\ref{tab:transfer} and Fig.~\\ref{fig:transfer} present transfer results")
p_5g_end = text.find(r"\section{Discussion, Practical Implications, and Limitations}")
assert p_5g_start != -1 and p_5g_end != -1, "sec5 g not found"
new_sec5_g = r"""Table~\ref{tab:transfer} and Fig.~\ref{fig:transfer} present transfer results across attack profiles. Detection AUROC remains robust ($\ge 0.856$). However, economic recovery plummets under unseen attack dynamics. Models trained only on naive pulses suffer a $-58.3\%$ recovery penalty against adaptive attacks. Multi-threat training restores resilience. It elevates naive recovery to $+49.0\%$. """
text = text[:p_5g_start] + new_sec5_g + "\n\n" + text[p_5g_end:]

# 7. Section VI
sec6_start = r"\section{Discussion, Practical Implications, and Limitations}" + "\n" + r"\label{sec:discussion_section}"
sec6_end = r"\section{Conclusion}"
new_sec6 = r"""\subsection{Why Deep Sequence Autoencoders Outperform Generative Priors}
Table~\ref{tab:detector_results} reveals a fundamental rift between reconstruction error and anomaly detection. Although the VAE achieved the lowest reconstruction error (\$7.85/MWh), its detection capability was near random (AUROC 0.534). Continuous Gaussian latent priors act as low-pass filters. During scarcity events, latent regularization pulls reconstructions toward intraday means (+42.8\% bias). This dampens reconstruction residuals below detection thresholds. Diffusion models encounter similar difficulties across multi-hub channels (AUROC 0.528). Auxiliary price streams add orthogonal noise without directional reverse-diffusion guidance. In contrast, recurrent autoencoders (GRU-AE: 0.882 AUROC; LSTM-AE: 0.859 AUROC) track diurnal cycles through hidden states. Their bottlenecks cannot compress abrupt price excursions. Sudden spikes produce sharp residual errors. Multi-hub GNN-AE achieves 0.985 AUROC. However, a paired bootstrap test against MV-LSTM yields a 95\% confidence interval of $[-0.102, +0.281]$ (including zero). This confirms that regional telemetry drives detection gains rather than graph attention complexity alone. Bypassing the Stage 1 iForest yields comparable AUROC ($0.869 \pm 0.041$ vs.\ $0.882$). However, inference latency surges $3.2\times$ ($1.14\,\text{ms} \to 3.65\,\text{ms}$). The pre-filter thus serves as an efficient screening gate.

\subsection{Why Tabular Q-Learning Outperforms Deep Neural Approximations}
DQN agents underperformed tabular controllers (\$5,246--\$5,931 vs.\ \$12,240) and heuristic baselines (\$13,089). Heavy-tailed scarcity rewards induce gradient instability and value overestimation in neural approximators. Conversely, tabular Q-learning on discrete tuples $s=(p_z, a_{\text{flag}}, s_{\text{soc}})$ ($|\mathcal{S}|=250$) converges strictly via Banach fixed-point contraction ($\gamma = 0.95 < 1$). Conditioning states on recurrent alerts quadruples test profits from \$3,090 to \$11,957. It simultaneously reduces cross-seed standard deviation by 89.9\% (a 99.0\% variance reduction). Furthermore, anomaly states suppress exploratory cycling during narrow spreads ($\le \$15$/MWh). This cuts annual degradation by 37.3\% (from 1,420 to 890 cycles).

\subsection{Mechanisms of Defensive Failure Under Adaptive Cyber-Attacks}
Table~\ref{tab:adv_detect} demonstrates that high statistical AUROC does not guarantee economic protection. Despite achieving 0.965 AUROC under adaptive attacks, defensive filtering caused net financial losses ($-24.0\%$ to $-31.6\%$, falling to $-58.3\%$ in transfer tests). Asymmetric misclassification penalties explain this breakdown. A true positive saves \$23.93 by suppressing synthetic spikes. However, a false alarm blocks discharge during authentic scarcity peaks. This incurs opportunity losses between \$64.28 and \$240.35 per event. Because adaptive raised-cosine attacks mimic genuine morning load ramps, the required break-even precision rises to $p^* = 0.898$. The classifier operates at precision $p=0.765$. Because operating precision falls below $p^*$, false-alarm penalties overwhelm mitigation benefits. In wholesale power markets, unmitigated exposure to subtle attacks can be financially preferable to over-filtering real price excursions.

\subsection{Sub-Hourly Scalability and Real-Time Grid Latency}
Benchmarking across 10,000 cycles confirms an end-to-end latency of 1.72\,ms (3.58\,ms for a 5-seed ensemble). This overhead represents 0.0012\% of a CAISO 5-minute dispatch window. Feature extraction requires 0.38\,ms, GRU-AE inference takes 1.14\,ms, XGBoost takes 0.18\,ms, and table lookup takes $<0.02$\,ms. On uncorrupted settlement telemetry, continuous filtering incurs a 1.8\% profit loss. This penalty reflects the baseline cost of online cyber insurance under nominal grid conditions.

\subsection{Practical Limitations and Threats to Validity}
Three operational limitations warrant mention:
(1) \textbf{Degradation Modeling:} Linear throughput wear ($c_{\text{deg}} = \$2.50$/MWh)~\cite{Xu_BESS_Degradation} accounts for cumulative cycling. However, it omits non-linear electro-thermal fatigue, depth-of-discharge effects, and temperature dynamics.
(2) \textbf{Market Scope:} Validation focuses on CAISO nodal settlements. Settlement rules and reserve products differ across the Electric Reliability Council of Texas (ERCOT) and PJM Interconnection (PJM).
(3) \textbf{Price-Taker Assumption:} The asset is modeled as a 10\,MW / 10\,MWh price-taker. Larger utility fleets require bi-level equilibrium bidding models to address price-maker feedback."""

text = replace_between(text, sec6_start, sec6_end, new_sec6)

# 8. Section VII (Conclusion)
sec7_start = r"\section{Conclusion}" + "\n" + r"\label{sec:conclusion}"
sec7_end = r"\section*{Data and Code Availability}"
new_sec7 = r"""Wholesale merchant storage faces an essential trade-off between monetizing rare scarcity spikes and mitigating cyber-telemetry corruption. This paper presented a causal dispatch architecture combining unsupervised recurrent autoencoders, tabular Q-learning, and asymmetric defensive filtering without price clairvoyance. Across 32,832 continuous settlement hours from CAISO, GRU-AE achieved 0.882 AUROC (0.985 for multi-hub spatial graphs). Anomaly conditioning quadrupled tabular Q-learning returns from \$3,090 to \$11,957. It reduced cross-seed policy variance by 99.0\% and lowered physical battery throughput degradation by 37.3\%. Under adversarial evaluation, defensive filtering recovered 71.6\% of lost revenue under naive spoofing. However, it incurred negative recovery (down to $-58.3\%$) against adaptive attacks due to severe false-alarm penalties. The derived break-even precision metric ($p^*$) proves that cyber-physical filters must be evaluated by net cash flow rather than classification accuracy alone. With 1.72\,ms execution latency and a 44.6\% revenue uplift from reserve co-optimization, this framework offers a practical blueprint for merchant storage operators. Future work will incorporate non-linear rainflow degradation models, multi-market validation across ERCOT and PJM, and strategic equilibrium bidding for price-maker storage fleets."""

text = replace_between(text, sec7_start, sec7_end, new_sec7)

# 9. Preamble spacing tweaks
text = re.sub(r'\\setlength\{\\textfloatsep\}\{.*?\}', r'\\setlength{\\textfloatsep}{3pt plus 1pt minus 1pt}', text)
text = re.sub(r'\\setlength\{\\floatsep\}\{.*?\}', r'\\setlength{\\floatsep}{3pt plus 1pt minus 1pt}', text)
text = re.sub(r'\\setlength\{\\intextsep\}\{.*?\}', r'\\setlength{\\intextsep}{3pt plus 1pt minus 1pt}', text)
text = re.sub(r'\\setlength\{\\dbltextfloatsep\}\{.*?\}', r'\\setlength{\\dbltextfloatsep}{3pt plus 1pt minus 1pt}', text)
text = re.sub(r'\\setlength\{\\dblfloatsep\}\{.*?\}', r'\\setlength{\\dblfloatsep}{3pt plus 1pt minus 1pt}', text)

# Table stretches
text = text.replace(r'\renewcommand{\arraystretch}{1.15}', r'\renewcommand{\arraystretch}{1.01}')
text = text.replace(r'\renewcommand{\arraystretch}{1.1}', r'\renewcommand{\arraystretch}{1.00}')
text = text.replace(r'\renewcommand{\arraystretch}{1.08}', r'\renewcommand{\arraystretch}{1.00}')

# Figures width adjustments
text = text.replace(r'\includegraphics[width=\columnwidth]{clean_soc.png}', r'\includegraphics[width=0.74\columnwidth]{clean_soc.png}')
text = text.replace(r'\includegraphics[width=\textwidth]{architecture.png}', r'\includegraphics[width=0.82\textwidth]{architecture.png}')
text = text.replace(r'\includegraphics[width=\columnwidth]{roc_curves.png}', r'\includegraphics[width=0.64\columnwidth]{roc_curves.png}')
text = text.replace(r'\includegraphics[width=\columnwidth]{test_timeline.png}', r'\includegraphics[width=0.74\columnwidth]{test_timeline.png}')
text = text.replace(r'\includegraphics[width=\textwidth]{profit_comparison.png}', r'\includegraphics[width=0.82\textwidth]{profit_comparison.png}')
text = text.replace(r'\includegraphics[width=\columnwidth]{breakeven_tradeoff.png}', r'\includegraphics[width=0.74\columnwidth]{breakeven_tradeoff.png}')
text = text.replace(r'\includegraphics[width=\columnwidth]{transfer_heatmap.png}', r'\includegraphics[width=0.74\columnwidth]{transfer_heatmap.png}')

with open('paper/build_clean.tex', 'w', encoding='utf-8') as f:
    f.write(text)

print("Saved paper/build_clean.tex successfully")

res = subprocess.run(['.\\tectonic.exe', 'paper\\build_clean.tex'], capture_output=True, text=True)
print('Tectonic exit:', res.returncode)
if res.returncode == 0:
    r = pypdf.PdfReader('paper/build_clean.pdf')
    print('TOTAL PAGES:', len(r.pages))
    for i, p in enumerate(r.pages, 1):
        lines = p.extract_text().splitlines()
        print(f'Page {i}: {len(lines)} lines | len={len(p.extract_text())}')
else:
    print('Tectonic error:\n', res.stderr[:500])
