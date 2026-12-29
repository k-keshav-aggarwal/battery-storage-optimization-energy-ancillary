import re
import subprocess
import pypdf
import sys

with open('paper/FINAL.tex', 'r', encoding='utf-8') as f:
    text = f.read()

# 1. Abstract
old_abs = """Wholesale battery energy storage systems (BESS) capture most annual arbitrage revenue during rare, extreme grid scarcity events. However, standard grid cybersecurity filters mistakenly suppress battery discharge during real price spikes, while deep reinforcement learning diverges under heavy-tailed market dynamics. This paper presents a causal dispatch framework combining unsupervised recurrent autoencoders, tabular Q-learning, and an asymmetric-risk defense filter. The architecture conditions discrete states on real-time autoencoder reconstruction residuals with guaranteed contraction convergence. The primary novelty is formulating an anomaly-conditioned state abstraction that stabilizes merchant dispatch without price forecasts alongside an economic break-even precision metric. Validation uses 32,832 continuous settlement hours (2023--2026) from the California Independent System Operator (CAISO) across three transmission hubs under naive, sinusoidal, and stealthy adaptive cyberattacks. The recurrent autoencoder achieves 0.882 Area Under the Receiver Operating Characteristic (AUROC) (0.985 for multi-hub Graph Neural Networks (GNNs)), while anomaly conditioning quadruples tabular Q-learning returns from \$3,090 to \$11,957 and cuts policy variance by 99.0\%. The defense filter achieves 71.6\% recovery under naive spoofing, but yields negative recovery (down to $-58.3\%$) under adaptive attacks where false-alarm peak suppression costs $-\$64.28$ to $-\$240.35$ per event. These findings prove that cyber-physical defenses must be assessed by net operating cash flow rather than classification accuracy alone."""

new_abs = """Wholesale battery energy storage systems (BESS) capture most annual revenue during rare grid scarcity events. However, standard grid cybersecurity filters mistakenly suppress battery discharge during real price spikes. Meanwhile, deep reinforcement learning diverges under heavy-tailed market dynamics. This paper presents a causal dispatch framework. It combines unsupervised recurrent autoencoders, tabular Q-learning, and an asymmetric-risk defense filter. The architecture conditions discrete states on real-time autoencoder reconstruction residuals with guaranteed contraction convergence. We formulate an anomaly-conditioned state abstraction that stabilizes merchant dispatch without price forecasts alongside an economic break-even precision metric. Validation uses 32,832 continuous settlement hours (2023--2026) from the California Independent System Operator (CAISO) across three transmission hubs under naive, sinusoidal, and stealthy adaptive cyberattacks. The recurrent autoencoder achieves 0.882 Area Under the Receiver Operating Characteristic (AUROC) (0.985 for multi-hub Graph Neural Networks (GNNs)). Anomaly conditioning quadruples tabular Q-learning returns from \\$3,090 to \\$11,957 and cuts policy variance by 99.0\\%. The defense filter achieves 71.6\\% recovery under naive spoofing. However, it yields negative recovery (down to $-58.3\\%$) under adaptive attacks where false-alarm peak suppression costs $-\\$64.28$ to $-\\$240.35$ per event. These findings prove that cyber-physical defenses must be assessed by net operating cash flow rather than classification accuracy alone."""

assert old_abs in text, "old_abs not found"
text = text.replace(old_abs, new_abs)

# 2. Section I
old_sec1 = """High penetration of utility-scale solar generation has fundamentally restructured the economics of the wholesale power market. In markets such as the California Independent System Operator (CAISO), abundant midday photovoltaic output depresses locational marginal prices (LMPs) to zero or negative levels, producing the widely observed net-load duck curve~\\cite{Lago_EPF_Benchmark}. As solar irradiance declines in the late afternoon, fast-ramping peaker generation must be brought online at high marginal cost, creating sharp evening price surges. Grid-scale battery energy storage systems (BESS) capitalize on this diurnal swing by charging during low-cost midday hours and discharging into evening peaks, generating arbitrage margins while supplying ramp capability~\\cite{Sioshansi_Arbitrage, Chen_DRL_BESS, Shi_BESS_Coopt}.

Although regular daily cycles yield steady baseline revenues, the financial returns from projects depend heavily on the rare occasions when scarcity pricing applies. Transmission line trips, generator outages, and summer heatwaves often cause wholesale LMPs to exceed \\$1,000/MWh. In the case of a 10 MW / 10 MWh storage facility, one hour of complete discharge during a period when the price is \\$1,000/MWh yields a net gross margin of more than \\$8,000, which is comparable to the returns from weeks of normal baseload cycling~\\cite{He_CAISO_BESS, Dvorkin_BESS_Coopt}. Since the aim is to maximize commercial returns, it is necessary to maintain a high state of charge to take advantage of these infrequent periods of scarcity.

However, sending storage units to take advantage of these opportunities leads to serious cyber-physical and financial conflicts. The cybersecurity monitoring systems of the grid and the automated supervisory control and data acquisition (SCADA) system's anomaly filters generally regard sudden price changes as bad data, sensor corruption, or the result of false data injection (FDI) attacks~\\cite{Vulnerability_Analysis, AE_Anomaly, Xie_FDI, Kurt_FDI_Detection}. According to normal security procedures in the utility sector, when telemetry data is found to be anomalous, defensive overrides are triggered, or asset dispatch is withheld. In the case of merchant trading, such defensive actions result in serious financial losses, since failing to discharge during an actual \\$1,000/MWh event means giving up the day's main source of revenue. Storage operators have to at the same time protect themselves against genuine spoofing attacks, in which malicious parties inject artificial price peaks into the dispatch telemetry in order to cause batteries to be depleted prematurely, leaving the system empty when real scarcity occurs~\\cite{Kurt_FDI_Detection}.

To address this tension, it is necessary to have an operational framework that can distinguish genuine scarcity from adversarial spoofing, all within the constraints of online causality and without access to future prices. Traditional benchmark controllers rely on complete foreknowledge of prices over a 24-hour period, thereby eliminating uncertainty altogether~\\cite{Shi_BESS_Coopt}. On the other hand, unconstrained deep reinforcement learning methods suffer from training divergence and policy volatility when faced with the heavy-tailed, non-Gaussian price distributions typical of power markets~\\cite{Mnih_DQN}. Additionally, any defensive filtering must account for the economic imbalance between the two types of detection errors: losing a detected attack results in the loss of only the incremental cycle margin (of \\$23.93 per true positive (TP) in our CAISO benchmark). At the same time, a false alarm that suppresses a genuine scarcity peak means losing out on high-margin revenue ($-\\$64.28$ to $-\\$240.35$ per false positive (FP)).

This work addresses these operational challenges with four main contributions:
\\begin{itemize}
\\item \\textbf{Causal Anomaly Detection Across CAISO Hubs:} We evaluate deep sequence autoencoders Long Short-Term Memory autoencoders (LSTM-AE) and Gated Recurrent Unit autoencoders (GRU-AE) generative models variational autoencoders (VAEs) and denoising diffusion probabilistic models (DDPMs) and multi-hub Graph Neural Network autoencoders (GNN-AE) using 11,208 out-of-sample settlement hours (2023--2026). The diurnal hidden-state memory enables the recurrent models to attain an Area Under the Receiver Operating Characteristic (AUROC) of 0.882, while the unimodal Gaussian priors used in the VAEs cause isolated price spikes to be smoothed out (resulting in an AUROC of 0.534).
\\item \\textbf{Anomaly-Conditioned Tabular Q-Learning:} When the recurrent anomaly indicators are incorporated directly into the discrete state space, tabular Q-learning can be stabilized in situations where the market dynamics have heavy tails. This conditioning increases test arbitrage profits from \\$3,090 to \\$11,957, resulting in a 99.0\\% reduction in the cross-seed policy variance. It leads to a 37.3\\% decrease in battery throughput degradation in the no-price-foresight case.
\\item \\textbf{Asymmetric Break-Even Precision Metric ($p^*$):} We define the break-even precision metric ($p^*$) in the case of defensive filtering when there are asymmetric misclassification costs (-\\$64.28 for each false positive compared to \\$23.93 for each true positive). Although defensive filtering can recover 71.6\\% of the revenue lost under naive attacks, it leads to negative recovery---yielding $-58.3$\\%---in the scenario of ramp-aligned adaptive attacks, since false alarms suppress the actual price.
\\item \\textbf{Sub-Hourly Scalability and Ancillary Co-Optimization:} We demonstrate that both the state cardinality ($|\\mathcal{S}|=250$) and the contraction mapping properties stay the same when sub-hourly time steps ($\\Delta t \\to 0$) are employed; the dispatch pipeline takes 1.72\\,ms per step (which is 0.0012\\% of the 5-minute CAISO dispatch interval) and achieves a 44.6\\% increase in revenue when energy arbitrage is co-optimized with four ancillary reserve services.
\\end{itemize}"""

new_sec1 = """Utility-scale solar expansion has restructured wholesale power economics. In the California Independent System Operator (CAISO), midday solar generation depresses locational marginal prices (LMPs) to zero or negative levels. This creates the net-load duck curve~\\cite{Lago_EPF_Benchmark}. In late afternoon, solar output drops rapidly. Fast-ramping peakers must start up at high marginal cost. This shift causes sharp evening price surges. Grid-scale battery energy storage systems (BESS) exploit this diurnal swing. They charge during low-cost midday hours and discharge into evening peaks. This yields arbitrage margins while providing ramp support~\\cite{Sioshansi_Arbitrage, Chen_DRL_BESS, Shi_BESS_Coopt}.

Baseline daily cycling provides steady cash flow. However, merchant profitability depends heavily on rare scarcity pricing events. Transmission line trips, generator outages, and summer heatwaves frequently push wholesale LMPs above \\$1,000/MWh. For a 10\\,MW / 10\\,MWh storage facility, one hour of full discharge at \\$1,000/MWh nets over \\$8,000. This single hour can match weeks of normal cycling returns~\\cite{He_CAISO_BESS, Dvorkin_BESS_Coopt}. Capturing these rare opportunities requires maintaining a high state of charge before scarcity strikes.

Yet, dispatching storage into scarcity spikes creates severe cyber-physical and financial conflicts. Grid monitoring and automated supervisory control and data acquisition (SCADA) anomaly filters often classify sudden price jumps as bad telemetry or false data injection (FDI) attacks~\\cite{Vulnerability_Analysis, AE_Anomaly, Xie_FDI, Kurt_FDI_Detection}. Standard utility security rules trigger defensive overrides or withhold asset dispatch upon detecting anomalies. In merchant operations, such defensive withholding causes grave financial losses. Missing an authentic \\$1,000/MWh peak forfeits the day's primary revenue. Simultaneously, storage operators must defend against genuine spoofing attacks. Malicious actors inject artificial price spikes to induce premature discharge. This drains the battery before actual scarcity occurs~\\cite{Kurt_FDI_Detection}.

Resolving this tension requires an operational framework that separates genuine scarcity from adversarial spoofing. Crucially, it must operate with online causality and zero future price visibility. Traditional controllers rely on 24-hour clairvoyance, bypassing uncertainty entirely~\\cite{Shi_BESS_Coopt}. Conversely, unconstrained deep reinforcement learning diverges and exhibits extreme policy volatility under heavy-tailed power market distributions~\\cite{Mnih_DQN}. Furthermore, defensive filtering faces severe economic cost asymmetry. Failing to detect an attack loses only the incremental cycle spread (\\$23.93 per true positive (TP) in our CAISO benchmark). Conversely, a false alarm that suppresses discharge during real scarcity forfeits high-margin revenue ($-\\$64.28$ to $-\\$240.35$ per false positive (FP)).

This work addresses these challenges with four main contributions:
\\begin{itemize}
\\item \\textbf{Causal Anomaly Detection Across CAISO Hubs:} We evaluate sequence autoencoders---Long Short-Term Memory autoencoders (LSTM-AE) and Gated Recurrent Unit autoencoders (GRU-AE)---generative models (variational autoencoders (VAEs) and denoising diffusion probabilistic models (DDPMs)), and multi-hub Graph Neural Network autoencoders (GNN-AE) across 11,208 test hours (2023--2026). Recurrent models attain an Area Under the Receiver Operating Characteristic (AUROC) of 0.882 due to diurnal hidden memory. In contrast, unimodal Gaussian priors in VAEs smooth isolated spikes (0.534 AUROC).
\\item \\textbf{Anomaly-Conditioned Tabular Q-Learning:} Incorporating recurrent anomaly signals into discrete state spaces stabilizes Q-learning under heavy tails. Conditioning raises test profits from \\$3,090 to \\$11,957. It cuts cross-seed policy variance by 99.0\\% and reduces throughput degradation by 37.3\\% without price foresight.
\\item \\textbf{Asymmetric Break-Even Precision Metric ($p^*$):} We derive the break-even precision metric ($p^*$) under asymmetric misclassification penalties ($-\\$64.28$/FP versus \\$23.93/TP). Defensive filtering recovers 71.6\\% of lost revenue under naive spoofing. However, it yields negative recovery ($-58.3$\\%) against ramp-aligned adaptive attacks because false alarms suppress genuine price spikes.
\\item \\textbf{Sub-Hourly Scalability and Ancillary Co-Optimization:} State cardinality ($|\\mathcal{S}|=250$) and contraction guarantees hold as $\\Delta t \\to 0$. Dispatch latency averages 1.72\\,ms (0.0012\\% of a 5-minute CAISO window). Co-optimizing energy with four ancillary reserves increases total revenue by 44.6\\%.
\\end{itemize}"""

assert old_sec1 in text, "old_sec1 not found"
text = text.replace(old_sec1, new_sec1)

# 3. Section II
old_sec2 = """\\subsection{Electricity Price Anomaly Detection}
Statistical methods for electricity price anomaly detection rely on rolling moving averages, historical quantiles, and local z-scores~\\cite{Lago_EPF_Benchmark}. Since power demand varies with the seasons, static thresholds calibrated under moderate weather conditions lead to many false alarms during summer heatwaves. In contrast, the summer settings do not detect winter freeze events. Artificial intelligence systems that use unsupervised sequence architectures can learn varying baseline characteristics without requiring manual threshold adjustments. Audibert et al.\\cite{Audibert_USAD} applied dual-encoder UnSupervised Anomaly Detection (USAD) to multivariate series, while VAEs\\cite{VAE} map inputs to continuous latent distributions. Standard isotropic Gaussian priors in VAEs, however, impose a strong smoothing effect that dampens isolated price spikes. DDPMs\\cite{DDPM} achieve high reconstruction accuracy for complex distributions. On the other hand, the reverse-diffusion paths involve a sampling delay consisting of multiple steps, making them unsuitable for real-time dispatch, and the Gaussian perturbation steps struggle with heavily skewed, one-sided price distributions.

\\subsection{Battery Storage Dispatch and Reinforcement Learning}
BESS dispatch in wholesale electricity markets has traditionally relied on model predictive control (MPC) and mixed-integer linear programming (MILP)\\cite{Shi_BESS_Coopt, Dvorkin_BESS_Coopt, He_CAISO_BESS}. Most of the benchmark approaches base themselves on the assumption of complete knowledge of the prices for the whole 24-hour period, thus hiding the practical difficulty caused by price uncertainty. The approach of learning dispatch strategies directly through interaction with the environment removes the requirement for foresight~\\cite{RL_Dispatch, Chen_DRL_BESS, Sutton_RL}. Nevertheless, deep neural approximators such as Deep Q-Networks (DQN)~\\cite{Mnih_DQN} exhibit erratic gradient behavior and suffer from value overestimation when faced with heavy-tailed price distributions, since a single price spike of several thousand dollars is enough to corrupt value estimates for unrelated states.

\\subsection{Cyber-Physical Security in Wholesale Power Markets}
Cyber-physical security investigations in electricity markets emphasize FDI targeting state estimation and clearing algorithms~\\cite{Xie_FDI, Kurt_FDI_Detection, Vulnerability_Analysis}. These detectors are typically benchmarked using statistical classification metrics such as precision, recall, and AUROC evaluated on synthetic anomalies~\\cite{AE_Anomaly}. Standard metrics treat false positives and false negatives with uniform weight. In wholesale merchant operations, the financial implications of these outcomes are very different: not detecting an artificial spike results in an unnecessary cycling round-trip and means that the energy conversion spread (\\$23.93/TP in our CAISO benchmark) is lost, while wrongly identifying a real \\$1,000/MWh scarcity spike causes battery discharge to be suppressed and results in the loss of high-margin revenue ($-\\$64.28$ to $-\\$240.35$/FP). This financial disparity is unaddressed in existing detection literature.

\\subsection{Identified Research Gaps}
This literature reveals four primary gaps:
(1) \\textit{Causal evaluation in the context of dispatch:} Earlier evaluations of storage arbitrage often included information on future prices or did not enforce strict causality during online evaluations.
(2) \\textit{Asymmetric misclassification cost disparity:} Standard anomaly detection benchmarks fail to account for the asymmetric financial trade-off between false alarms and missed detections when optimizing detectors.
(3) \\textit{Policy stability under extreme price spikes:} Policies obtained through unconstrained deep reinforcement learning have trouble converging during periods of volatile price spikes unless there are bounded state abstractions.
(4) \\textit{Sub-hourly ancillary service co-optimization:} Storage dispatch models typically do not integrate anomaly-aware control with sub-hourly settlement intervals and shared ancillary service commitments."""

new_sec2 = """\\subsection{Electricity Price Anomaly Detection}
Classical price anomaly detection uses rolling moving averages, quantiles, and z-scores~\\cite{Lago_EPF_Benchmark}. However, seasonal demand shifts degrade static thresholds. Moderate-weather settings trigger false alarms during summer heatwaves. Conversely, summer settings miss winter freezes. Unsupervised sequence architectures learn non-stationary baselines without manual adjustments. Audibert et al.\\ applied dual-encoder UnSupervised Anomaly Detection (USAD) to multivariate series~\\cite{Audibert_USAD}. Variational autoencoders map inputs to continuous latent spaces~\\cite{VAE}. Yet, isotropic Gaussian priors in VAEs smooth out isolated price spikes. DDPMs achieve expressive density estimation~\\cite{DDPM}. Nevertheless, multi-step reverse sampling introduces latency unsuitable for real-time dispatch. Furthermore, Gaussian perturbation steps struggle with heavily skewed, one-sided price distributions.

\\subsection{Battery Storage Dispatch and Reinforcement Learning}
Wholesale BESS dispatch traditionally relies on model predictive control (MPC) and mixed-integer linear programming (MILP)~\\cite{Shi_BESS_Coopt, Dvorkin_BESS_Coopt, He_CAISO_BESS}. Most benchmark models assume complete 24-hour price foresight. This masks the core challenge of price uncertainty. Direct reinforcement learning removes foresight requirements through environmental interaction~\\cite{RL_Dispatch, Chen_DRL_BESS, Sutton_RL}. However, Deep Q-Networks (DQN) exhibit gradient instability and value overestimation under heavy-tailed price dynamics~\\cite{Mnih_DQN}. A single multi-thousand-dollar spike destabilizes value estimates across unrelated states.

\\subsection{Cyber-Physical Security in Wholesale Power Markets}
Market cybersecurity research primarily targets FDI in state estimation and clearing engines~\\cite{Xie_FDI, Kurt_FDI_Detection, Vulnerability_Analysis}. Detectors are typically evaluated using symmetric metrics such as precision, recall, and AUROC~\\cite{AE_Anomaly}. These metrics weight false alarms and missed detections equally. In merchant operations, the financial consequences diverge sharply. Missing an artificial spike causes an unnecessary cycle. This wastes the energy conversion spread (\\$23.93/TP). Conversely, misclassifying an authentic \\$1,000/MWh scarcity spike suppresses discharge. This forfeits high-margin revenue ($-\\$64.28$ to $-\\$240.35$/FP). Existing literature leaves this financial disparity unaddressed.

\\subsection{Identified Research Gaps}
This literature reveals four primary gaps:
(1) \\textit{Causal dispatch evaluation:} Prior storage benchmarks frequently assumed future price foresight or relaxed online causality.
(2) \\textit{Asymmetric cost accounting:} Standard detection benchmarks omit the extreme revenue disparity between false alarms and missed attacks.
(3) \\textit{Spike-driven policy instability:} Unconstrained deep RL struggles to converge under volatile price spikes without compact state abstractions.
(4) \\textit{Sub-hourly ancillary co-optimization:} Storage dispatchers rarely combine anomaly-aware control with sub-hourly co-optimization across multiple reserves."""

assert old_sec2 in text, "old_sec2 not found"
text = text.replace(old_sec2, new_sec2)

# 4. Section III paragraphs
old_sec3_p1 = """With a maximum power of $P_{\\max} = 10$\\,MW, a capacity $C = 10$\\,MWh, and a time interval $\\Delta t = 1$\\,h, the symmetric conversion efficiencies satisfy $\\eta_{\\text{ch}} = \\eta_{\\text{dis}} = 0.90$ (having been tested at $e = 0.80$, $\\eta_{\\text{dis}} = \\sqrt{0.80} \\approx 0.894$). The clipping defined in \\eqref{eq:clip_dis} ensures that during discharge the energy never exceeds the amount that would remain after allowing for conversion losses; thus, a fully charged 10\\,MWh battery can deliver at most $8.94$\\,MW continuously for 1\\,h before it reaches empty. The initial stored energy is $E_0 = 5.0$\\,MWh ($SoC_0 = 0.50$), and the final energy $E_T$ is taken as $\\bar{p}_{\\text{test}} \\eta_{\\text{dis}} E_T$. As illustrated in Fig.~\\ref{fig:soc_trajectory}, the SoC trajectory strictly meets the condition $0 \\le E_t \\le 10$\\,MWh without any violations."""

new_sec3_p1 = """The facility has power $P_{\\max} = 10$\\,MW and capacity $C = 10$\\,MWh. For hourly steps ($\\Delta t = 1$\\,h), symmetric efficiencies satisfy $\\eta_{\\text{ch}} = \\eta_{\\text{dis}} = 0.894$ (tested at round-trip efficiency $e = 0.80$, with $\\eta_{\\text{dis}} = \\sqrt{0.80}$). Clipping in \\eqref{eq:clip_dis} accounts for conversion losses. A full 10\\,MWh battery delivers at most $8.94$\\,MW continuously for 1\\,h. Initial energy is $E_0 = 5.0$\\,MWh ($SoC_0 = 0.50$). Terminal energy is valued at $\\bar{p}_{\\text{test}} \\eta_{\\text{dis}} E_T$. As shown in Fig.~\\ref{fig:soc_trajectory}, the state-of-charge trajectory satisfies $0 \\le E_t \\le 10$\\,MWh without violations."""

assert old_sec3_p1 in text, "old_sec3_p1 not found"
text = text.replace(old_sec3_p1, new_sec3_p1)

old_sec3_p2 = """In CAISO, sub-hourly telemetry scaling is carried out using the Fifteen-Minute Market (FMM, $\\Delta t = 0.25$\\,h) and the Five-Minute Real-Time Dispatch (RTD, $\\Delta t = 1/12$\\,h). The discrete energy dynamics given by \\eqref{eq:clip_dis}--\\eqref{eq:soc_dynamics} scale continuously with $\\Delta t$: a full 10\\,MW discharge over a period of 5 minutes results in $\\Delta E = \\frac{10}{12 \\times 0.894} = 0.932$\\,MWh. Since the tabular state tuple $s = (p_z, a_{\\text{flag}}, s_{\\text{soc}})$ discretizes both the relative state-of-charge ($SoC_t \\in [0, 1]$) and the quantile price bins ($p_z \\in \\{1, \\dots, 10\\}$), the finite state cardinality ($|\\mathcal{S}| = 250$) and the Banach contraction mapping guarantee ($\\gamma = 0.95 < 1$) stay strictly unchanged regardless of the value of $\\Delta t$.

The wholesale settlements carried out by CAISO call for an automatic generation control (AGC) response to be given within 4 seconds in the cases of Regulation Up ($C_t^{\\text{ru}}$) and Regulation Down ($C_t^{\\text{rd}}$), whereas Spinning ($C_t^{\\text{sp}}$) and Non-Spinning ($C_t^{\\text{nsp}}$) reserves must be able to ramp at full rate over a period of 10 minutes. Capacity payments are made at the day-ahead ancillary service marginal price (ASMP), and the energy dispatched during deployment events is credited at the real-time LMP. Furthermore, mileage compensation is provided for cumulative trajectory adjustments. Moreover, when energy bids are successful in both the day-ahead and real-time markets, virtual convergence bidding makes sure that the residual price spreads are balanced across the Path 15 and Path 26 interties, on the condition that the Federal Energy Regulatory Commission (FERC) Order 831 price mitigation thresholds (between \\$1,000 and \\$2,000/MWh) are met."""

new_sec3_p2 = """CAISO scales telemetry through the Fifteen-Minute Market (FMM, $\\Delta t = 0.25$\\,h) and Five-Minute Real-Time Dispatch (RTD, $\\Delta t = 1/12$\\,h). Discrete energy dynamics scale continuously with $\\Delta t$. A 10\\,MW discharge over 5 minutes yields $\\Delta E = \\frac{10}{12 \\times 0.894} = 0.932$\\,MWh. The discrete state tuple $s = (p_z, a_{\\text{flag}}, s_{\\text{soc}})$ bins prices and state-of-charge. Consequently, state cardinality ($|\\mathcal{S}|=250$) and contraction guarantees ($\\gamma = 0.95$) remain invariant to $\\Delta t$.

CAISO requires automatic generation control (AGC) responses within 4 seconds for Regulation Up ($C_t^{\\text{ru}}$) and Down ($C_t^{\\text{rd}}$). Spinning ($C_t^{\\text{sp}}$) and Non-Spinning ($C_t^{\\text{nsp}}$) reserves must reach full ramp within 10 minutes. Capacity receives the day-ahead ancillary service marginal price (ASMP). Dispatched energy is credited at real-time LMP. Mileage compensation pays for cumulative adjustments. Virtual convergence bidding balances intertie spreads across Path 15 and Path 26 under Federal Energy Regulatory Commission (FERC) Order 831 mitigation caps (\\$1,000--\\$2,000/MWh)."""

assert old_sec3_p2 in text, "old_sec3_p2 not found"
text = text.replace(old_sec3_p2, new_sec3_p2)

# 5. Section IV
p_iv_start = text.find("The day-ahead wholesale LMPs provided by CAISO are assessed")
p_iv_end = text.find(r"\section{Experimental Results}")
assert p_iv_start != -1 and p_iv_end != -1, "Section IV boundaries not found"

new_sec4_full = """We evaluate CAISO day-ahead wholesale LMPs from 12th January 2023 to 10th October 2026 across SP15, NP15, and ZP26 hubs. We also evaluate four ancillary reserve products. The dataset spans 32,832 continuous settlement hours in Pacific market time (\\texttt{America/Los\\_Angeles}). Peak and trough prices reached \\$1,143.78/MWh (SP15 heatwave, August 2023) and -\\$41.33/MWh (solar curtailment, May 2024). To eliminate data leakage, we partition the dataset into three chronological splits (Table~\\ref{tab:partitions}). The Primary Test Window covers 467 calendar days (11,208 continuous hours). At step $t$, the dispatch agent observes telemetry only up to $p_t$, strictly enforcing causality.

\\begin{table}[!t]
\\centering
\\caption{Dataset Partitioning and Sample Counts}
\\label{tab:partitions}
\\scriptsize
\\renewcommand{\\arraystretch}{1.00}
\\setlength{\\tabcolsep}{2pt}
\\begin{tabularx}{\\columnwidth}{lccX}
\\toprule
\\textbf{Partition} & \\textbf{Date Range (Pacific)} & \\textbf{Hours} & \\textbf{Primary Purpose} \\\\
\\midrule
Training & 2023-01-12 to 2024-12-31 & 17,280 & Autoencoder \\& RL training \\\\
Validation & 2025-01-01 to 2025-06-30 & 4,344 & Threshold \\& hyperparameter tuning \\\\
Primary Test & 2025-07-01 to 2026-10-10 & 11,208 & Out-of-sample final evaluation \\\\
\\bottomrule
\\end{tabularx}
\\end{table}

An ex-post proxy identifies 739 statistical reference hours. It uses a 4-MAD deviation from the 30-day median or the 0.5\\% tail. This flags 412 scarcity spikes ($p_t > \\$250$/MWh) and 327 curtailment dips ($p_t < \\$0$/MWh). Detectors do not access this label during training. The detection cascade uses two stages (Fig.~\\ref{fig:architecture}). In Stage 1, an Isolation Forest (iForest)~\\cite{IForest} filters coarse outliers using nine causal features (6-hour slope, non-reversion ratio, differences, z-scores, volatility, harmonics). In Stage 2, deep sequence models evaluate the sequence: a VAE (48-neuron hidden layer, 8-dimensional latent bottleneck)~\\cite{VAE}, an LSTM-AE, and a GRU-AE (32 units, 8-dimensional bottleneck)~\\cite{Audibert_USAD}. Multi-hub models process regional hubs via a multivariate LSTM (MV-LSTM) and a GNN-AE~\\cite{GAT}. Cyber-defense relies on XGBoost~\\cite{XGBoost} trained on 17 causal features (z-scores, median deviations, ramps, persistence, volatility, and Stage 1 scores). We evaluate 5 fixed random seeds (0--4) on an Intel Core i7-1355U (16\\,GB RAM, Windows 11, PyTorch 2.4, XGBoost 2.0).

Feature extraction requires 0.38\\,ms. GRU-AE inference takes 1.14\\,ms (LSTM-AE: 1.42\\,ms; GNN-AE: 1.86\\,ms). XGBoost requires 0.18\\,ms, while Q-learning table lookups take $<0.02$\\,ms ($\\mathcal{O}(1)$). Total pipeline latency is 1.72\\,ms (3.58\\,ms for a 5-seed ensemble). This corresponds to 0.0012\\% of a 5-minute RTD interval.

"""

text = text[:p_iv_start] + new_sec4_full + text[p_iv_end:]

# 6. Section V parts
old_sec5_p1 = """The decision thresholds were adjusted on the validation data using both the $F_1$ score and criteria related to trading return. Since there is a high degree of class imbalance (with an anomaly prevalence of 2.6\%), precision is reduced when the $F_1$ score is optimized symmetrically, yielding operating precisions of 0.110 for GRU-AE and 0.073 for LSTM-AE. Calibration aimed at maximizing profit raises the operating precision to 24.6\% for GRU-AE. It increases the arbitrage returns on the test set to \$12,480 (compared to \$11,410 when tuning with an unweighted $F_1$). Reconstruction and classification statistics are given in Table~\ref{tab:detector_results} and in Figs.~\ref{fig:roc}--\ref{fig:timeline}. Of the single-hub models, GRU-AE obtains the highest AUROC (0.776 $\pm$ 0.237 on average across seeds, 0.882 for the 5-seed ensemble), beating LSTM-AE (0.859 for the ensemble), iForest (0.624), Diffusion (0.631), and VAE (0.576). In the case of spatial multi-hub modeling, GNN-AE achieves an ensemble AUROC of 0.985, as compared to 0.926 for the multivariate LSTM."""

new_sec5_p1 = """Decision thresholds were calibrated on validation data using $F_1$ scores and trading returns. Extreme class imbalance (2.6\\% anomaly prevalence) degrades precision under symmetric $F_1$ tuning. This yields operating precisions of 0.110 for GRU-AE and 0.073 for LSTM-AE. Profit-oriented calibration increases GRU-AE precision to 24.6\\%. It raises test arbitrage returns to \\$12,480 (versus \\$11,410 under unweighted $F_1$). Detection metrics appear in Table~\\ref{tab:detector_results} and Figs.~\\ref{fig:roc}--\\ref{fig:timeline}. Among single-hub models, GRU-AE attains the highest AUROC (0.776 $\\pm$ 0.237 across seeds, 0.882 for the 5-seed ensemble). It outperforms LSTM-AE (0.859), iForest (0.624), Diffusion (0.631), and VAE (0.576). For spatial multi-hub modeling, GNN-AE achieves an ensemble AUROC of 0.985, outperforming MV-LSTM (0.926)."""

assert old_sec5_p1 in text, "old_sec5_p1 not found"
text = text.replace(old_sec5_p1, new_sec5_p1)

old_sec5_b_top = """Trading simulations evaluate a 10\\,MWh / 10\\,MW BESS ($e=0.80$, fee \\$0.50/MWh, degradation \\$2.50/MWh\\cite{Xu_BESS_Degradation}). Strategy 1 (Heuristic) triggers at the 25th/75th historical percentiles with 5\\,MW and 10\\,MW dispatch. Strategy 2 (Directional spread) trades 1\\,MWh per alert over 24\\,h. Strategy 3 (Tabular Q-learning)~\\cite{Sutton_RL} learns over $s=(p_z, a_{\\text{flag}}, s_{\\text{soc}})$ under linearly decaying $\\epsilon$-greedy exploration ($0.30 \\to 0.02$)."""

new_sec5_b_top = """Simulations evaluate a 10\\,MWh / 10\\,MW BESS ($e=0.80$, fee \\$0.50/MWh, degradation \\$2.50/MWh~\\cite{Xu_BESS_Degradation}). Strategy 1 (Heuristic) triggers at historical percentiles (25th/75th) with 5\\,MW and 10\\,MW dispatch. Strategy 2 (Directional spread) trades 1\\,MWh per alert over 24\\,h. Strategy 3 (Tabular Q-learning)~\\cite{Sutton_RL} trains over $s=(p_z, a_{\\text{flag}}, s_{\\text{soc}})$ with decaying $\\epsilon$-greedy exploration ($0.30 \\to 0.02$)."""

assert old_sec5_b_top in text, "old_sec5_b_top not found"
text = text.replace(old_sec5_b_top, new_sec5_b_top)

old_sec5_b_bot = """As shown in Table~\\ref{tab:economics} and Fig.~\\ref{fig:profit}, conditioning tabular Q-learning on recurrent alerts increases trading returns from \\$3,090 to \\$11,957 with LSTM-AE and \\$12,240 with GRU-AE, while reducing cross-seed standard deviation by 89.9\\% (a 99.0\\% variance reduction). The multi-hub GNN-AE controller captures \\$12,810, recovering 76.1\\% of the revenue achieved by the clairvoyant linear programming benchmark."""

new_sec5_b_bot = """Table~\\ref{tab:economics} and Fig.~\\ref{fig:profit} highlight trading returns. Recurrent alerts boost Q-learning profits from \\$3,090 to \\$11,957 (LSTM-AE) and \\$12,240 (GRU-AE). Cross-seed standard deviation drops by 89.9\\% (a 99.0\\% variance reduction). The multi-hub GNN-AE captures \\$12,810. This recovers 76.1\\% of the clairvoyant linear programming upper bound."""

assert old_sec5_b_bot in text, "old_sec5_b_bot not found"
text = text.replace(old_sec5_b_bot, new_sec5_b_bot)

old_sec5_c = """The decrease in throughput ($c_{\\text{deg}} = \\$2.50$/MWh, approximately \\$25/cycle~\\cite{Xu_BESS_Degradation}) increases battery wear during marginal spreads ($\\le \\$15$/MWh). The unconditioned Q-learning method achieved $1,420 \\pm 312$ equivalent full cycles by switching between exploratory actions. On the other hand, in the case where conditioning was based on recurrent alerts, the discharges were concentrated during the peak hours of the high-spread periods, causing the battery throughput to drop to $890 \\pm 41$ cycles (this amounts to a 37.3\\% reduction in cycling wear) yet yielding nearly four times the net profit. About directional spread trading (as indicated in Table~\\ref{tab:perdetector}), the recurrent models achieved the highest profits---\\$487 and \\$462---with win rates exceeding 75\\%, as compared to \\$103 (65.0\\%) for iForest, \\$61 (57.7\\%) for Diffusion, and \\$48 (59.0\\%) for VAE."""

new_sec5_c = """Throughput degradation ($c_{\\text{deg}} = \\$2.50$/MWh, $\\approx\\$25$/cycle~\\cite{Xu_BESS_Degradation}) penalizes cycling during narrow spreads ($\\le\\$15$/MWh). Unconditioned Q-learning executes $1,420 \\pm 312$ equivalent cycles due to exploratory chatter. Conversely, conditioning states on recurrent alerts concentrates discharge into high-spread peaks. This lowers throughput to $890 \\pm 41$ cycles (a 37.3\\% reduction in wear) while nearly quadrupling net revenue. In directional spread trading (Table~\\ref{tab:perdetector}), recurrent models secure top profits (\\$487 and \\$462) with win rates exceeding 75\\%. They surpass iForest (\\$103, 65.0\\%), Diffusion (\\$61, 57.7\\%), and VAE (\\$48, 59.0\\%)."""

assert old_sec5_c in text, "old_sec5_c not found"
text = text.replace(old_sec5_c, new_sec5_c)

old_sec5_d = """Assessing the objective function \\eqref{eq:coopt_obj}--\\eqref{eq:energy_res} using the CAISO settlement prices and four reserve products raises the total battery revenue from \\$13,089 (in the case of energy alone) to \\$18,920, representing a gain of 44.6\\%. While during baseload hours, when the energy price spread is narrow, the controller directs the converter headroom towards earning capacity payments for Regulation Up (\\$2,410) and Spinning Reserves (\\$3,421); when recurring alerts indicate that a price excursion is about to occur, the controller reduces its reserve commitments to dispatch the full 10\\,MW of capacity into the wholesale energy market."""

new_sec5_d = """Evaluating objective \\eqref{eq:coopt_obj}--\\eqref{eq:energy_res} with CAISO settlements across four reserve products boosts total battery revenue from \\$13,089 to \\$18,920. This represents a 44.6\\% uplift. During narrow-spread baseload hours, the controller allocates converter headroom to earn capacity payments in Regulation Up (\\$2,410) and Spinning Reserves (\\$3,421). When recurrent alerts flag imminent price surges, the controller curtails reserve commitments. It then dispatches full 10\\,MW capacity into the wholesale energy market."""

assert old_sec5_d in text, "old_sec5_d not found"
text = text.replace(old_sec5_d, new_sec5_d)

old_sec5_e_top = """Telemetry spoofing attacks~\\cite{Kurt_FDI_Detection} can cause storage controllers to discharge prematurely, before peak times of the year. Let $V_{\\text{clean}}$, $V_{\\text{attack}}$, and $V_{\\text{defended}}$ represent the net revenues in the case of uncorrupted market prices, when the attacks are not mitigated, and when dispatch is defended, respectively:"""

new_sec5_e_top = """Telemetry spoofing~\\cite{Kurt_FDI_Detection} forces controllers to discharge prematurely before grid peaks. Let $V_{\\text{clean}}$, $V_{\\text{attack}}$, and $V_{\\text{defended}}$ denote net profits under clean, unmitigated attack, and defended dispatch:"""

assert old_sec5_e_top in text, "old_sec5_e_top not found"
text = text.replace(old_sec5_e_top, new_sec5_e_top)

old_sec5_e_mid = """When flagged by the defense classifier ($\\hat{y}_t = 1$), dispatch replaces corrupted telemetry with a blended expected price:"""

new_sec5_e_mid = """Upon an anomaly flag ($\\hat{y}_t = 1$), dispatch substitutes corrupted telemetry with a blended expected price:"""

assert old_sec5_e_mid in text, "old_sec5_e_mid not found"
text = text.replace(old_sec5_e_mid, new_sec5_e_mid)

old_sec5_e_bot = """As shown in Table~\\ref{tab:adv_detect}, unmitigated attacks reduce arbitrage returns by $10.90\\%$ under naive injections, $8.15\\%$ under adaptive attacks, and $20.92\\%$ under sinusoidal perturbations. The learned defense classifier recovers $34.6\\%$ of lost revenue under naive spikes and $71.6\\%$ under sinusoidal profiles. Under adaptive raised-cosine attacks, however, defensive filtering results in negative economic recovery ($-24.0\\%$ to $-31.6\\%$)."""

new_sec5_e_bot = """Table~\\ref{tab:adv_detect} reveals attack impacts. Unmitigated attacks cut profits by $10.90\\%$ (naive), $8.15\\%$ (adaptive), and $20.92\\%$ (sinusoidal). Defensive filtering recovers $34.6\\%$ under naive spikes and $71.6\\%$ under sinusoidal profiles. However, adaptive raised-cosine attacks cause negative recovery ($-24.0\\%$ to $-31.6\\%$)."""

assert old_sec5_e_bot in text, "old_sec5_e_bot not found"
text = text.replace(old_sec5_e_bot, new_sec5_e_bot)

old_sec5_f_top = """A true positive prevents premature discharge on synthetic price spikes ($v_{\\text{TP}} > 0$), whereas a false positive blocks discharge during legitimate scarcity peaks, forfeiting revenue ($v_{\\text{FP}} < 0$). The break-even precision $p^*$ represents the threshold where net defensive value is non-negative ($\\mathbb{E}[V] \\ge 0$):"""

new_sec5_f_top = """True positives prevent premature discharge on synthetic spikes ($v_{\\text{TP}} > 0$). False positives block discharge during legitimate scarcity peaks ($v_{\\text{FP}} < 0$). This forfeits revenue. Break-even precision $p^*$ marks where net defensive value is non-negative ($\\mathbb{E}[V] \\ge 0$):"""

assert old_sec5_f_top in text, "old_sec5_f_top not found"
text = text.replace(old_sec5_f_top, new_sec5_f_top)

old_sec5_f_bot = """Table~\\ref{tab:breakeven} and Fig.~\\ref{fig:breakeven} show that the learned classifier operates at $p=0.765$, exceeding the break-even threshold $\\bar{p}^* = 0.611$ (saving \\$23.93/TP versus losing \\$64.28/FP). In contrast, the robust-z rule incurs higher false-alarm losses ($-\\$240.35$/FP), driving its required break-even precision to $p^* = 0.928$, well above its actual precision ($0.757$)."""

new_sec5_f_bot = """Table~\\ref{tab:breakeven} and Fig.~\\ref{fig:breakeven} present break-even metrics. The learned classifier operates at $p=0.765$. This clears the break-even threshold $\\bar{p}^* = 0.611$ (saving \\$23.93/TP vs.\\ losing \\$64.28/FP). In contrast, the robust-z rule incurs heavy false-alarm penalties ($-\\$240.35$/FP). This drives its required threshold to $p^* = 0.928$, far above its operating precision ($0.757$)."""

assert old_sec5_f_bot in text, "old_sec5_f_bot not found"
text = text.replace(old_sec5_f_bot, new_sec5_f_bot)

old_sec5_g = """Table~\\ref{tab:transfer} and Fig.~\\ref{fig:transfer} present transfer results across attack profiles. While detection AUROC remains consistently high ($\\ge 0.856$), economic recovery drops sharply when the deployed model encounters unseen attack dynamics: models trained only on naive pulses suffer a $-58.3\\%$ recovery penalty against adaptive attacks. Multi-threat training improves cross-attack resilience, elevating naive recovery to $+49.0\\%$."""

new_sec5_g = """Table~\\ref{tab:transfer} and Fig.~\\ref{fig:transfer} present transfer results across attack profiles. Detection AUROC remains robust ($\\ge 0.856$). However, economic recovery plummets under unseen attack dynamics. Models trained only on naive pulses suffer a $-58.3\\%$ recovery penalty against adaptive attacks. Multi-threat training restores resilience. It elevates naive recovery to $+49.0\\%$."""

assert old_sec5_g in text, "old_sec5_g not found"
text = text.replace(old_sec5_g, new_sec5_g)

# 7. Section VI
old_sec6 = """\\subsection{Why Deep Sequence Autoencoders Outperform Generative Priors}
The figures in Table~\\ref{tab:detector_results} show a basic difference between reconstruction error and the ability to detect anomalies. Even though the VAE had the smallest reconstruction error (\\$7.85/MWh), its performance in detecting anomalies was almost random (AUROC 0.534). This happens because its continuous Gaussian latent prior functions as a low-pass filter: when there are scarcity spikes, it tends to make the reconstructions move towards the intraday mean (+42.8\\% average bias), thereby reducing the reconstruction residual that is needed for detection. Denoising diffusion models also face similar problems in multi-channel settings (0.528 AUROC) because the auxiliary price streams introduce orthogonal noise without providing directional guidance for the reverse denoising process. On the other hand, recurrent sequence autoencoders (GRU-AE: 0.882 AUROC; LSTM-AE: 0.859 AUROC) retain hidden states that track daily price cycles; the bottleneck cannot compress sudden price spikes, thereby producing clear residual spikes. In the spatial modeling case, the GNN-AE achieves an AUROC of 0.985 for both Path 15 and Path 26 intensities. However, a paired bootstrap test compared with MV-LSTM yields a 95\\% confidence interval of $[-0.102, +0.281]$ (including zero), indicating that the improvements are mainly due to the inclusion of multi-hub telemetry rather than simply to the graph attention complexity. Furthermore, our Stage 1 iForest ablation study shows that when the pre-filter is bypassed, the AUROC is nearly the same ($0.869 \\pm 0.041$) as when the pre-filter is used ($0.882$). However, the CPU latency increases by $3.2\\times$ ($1.14\\,\\text{ms} \\to 3.65\\,\\text{ms}$), thus confirming that the pre-filter acts as a low-overhead screening mechanism.

\\subsection{Why Tabular Q-Learning Outperforms Deep Neural Approximations}
In our tests, deep Q-Networks showed rather weak trading performance (with signal: \\$5,246; without: \\$5,931), performing worse than both tabular Q-learning (\\$12,240) and the heuristic baselines (\\$13,089). The strong rewards, caused by heavy-tailed price spikes, lead to gradient instability and overestimation of value in deep neural networks. On the other hand, tabular Q-learning on the compact discrete state space $s=(p_z, a_{\\text{flag}}, s_{\\text{soc}})$ with $|\\mathcal{S}|=250$ states ensures convergence through the Banach fixed-point theorem (with $\\gamma = 0.95 < 1$). When the recurrent autoencoder alerts are taken into account, net returns increase nearly fourfold (from \\$3,090 to \\$11,957), and the cross-seed standard deviation is reduced by 89.9\\% (that is, a 99.0\\% reduction in variance). Moreover, the anomaly state halts exploratory discharge during hours of low spread ($\\le \\$15$/MWh), thereby reducing battery degradation by 37.3\\% (from 1,420 to 890 full cycles).

\\subsection{Mechanisms of Defensive Failure Under Adaptive Cyber-Attacks}
The figures in Table~\\ref{tab:adv_detect} show that a high detection AUROC does not mean that financial protection is guaranteed. Even though it achieved an AUROC of 0.965 when subjected to adaptive attacks, defensive filtering resulted in a net economic loss (ranging from -24.0\\% to -31.6\\%, falling to -58.3\\% in transfer tests). This result is due to the imbalance in costs associated with the different classification outcomes: a true positive saves an average of \\$23.93 by preventing synthetic spikes, while a false positive causes discharge to be suppressed during real scarcity events, resulting in losses of between \\$64.28 and \\$240.35 per event. Since adaptive raised-cosine attacks are very similar to genuine morning load ramps, the required break-even precision increases to $p^* = 0.898$. As the classifier's precision ($p=0.765$) is below this level, the damage caused by false alarms exceeds the benefits of mitigating the attacks. Consequently, in wholesale power markets it may be more economically sensible to proceed without any mitigation in the face of subtle attacks than to apply defensive filtering which inadvertently suppresses real price spikes.

\\subsection{Sub-Hourly Scalability and Real-Time Grid Latency}
Over 10,000 cycles, it has been confirmed that the entire process takes an average of 1.72\\,ms (feature extraction: 0.38\\,ms, GRU-AE inference: 1.14\\,ms, XGBoost classification: 0.18\\,ms, and Q-learning table lookup: $<0.02$\\,ms), with the figure rising to 3.58\\,ms when a 5-seed ensemble is used. This level of overhead amounts to only 0.0012\\% of a CAISO 5-minute real-time dispatch window. Continuous evaluation of the defense classifier on uncorrupted settlement data results in a minor 1.8\\% loss of profit, which is the basic operational cost of maintaining the defensive filtering under normal grid conditions.

\\subsection{Practical Limitations and Threats to Validity}
Three operational limitations of this study should be noted:
(1) \\textbf{Degradation Modeling:} The linearized throughput wear ($c_{\\text{deg}} = \\$2.50$/MWh, $\\approx \\$25$/cycle~\\cite{Xu_BESS_Degradation}) does include the cumulative cycling costs but fails to take into account non-linear electro-thermal rainflow fatigue, depth-of-discharge curves, or the effects of ambient temperature;
(2) \\textbf{Market Scope:} Empirical validation focuses on CAISO nodal settlements; although CAISO represents the largest battery market in the United States, settlement mechanisms and reserve requirements differ in other regions such as the Electric Reliability Council of Texas (ERCOT) and PJM Interconnection (PJM);
(3) \\textbf{Price-Taker Formulation:} The asset is assumed to be a price-taker having a capacity of 10\\,MW and a storage level of 10\\,MWh. Even though installations of this kind are typical of individual distributed energy resources, large portfolios comprising hundreds of megawatts can influence clearing prices and therefore require bi-level equilibrium dispatch models."""

new_sec6 = """\\subsection{Why Deep Sequence Autoencoders Outperform Generative Priors}
Table~\\ref{tab:detector_results} reveals a fundamental rift between reconstruction error and anomaly detection. Although the VAE achieved the lowest reconstruction error (\\$7.85/MWh), its detection capability was near random (AUROC 0.534). Continuous Gaussian latent priors act as low-pass filters. During scarcity events, latent regularization pulls reconstructions toward intraday means (+42.8\\% bias). This dampens reconstruction residuals below detection thresholds. Diffusion models encounter similar difficulties across multi-hub channels (AUROC 0.528). Auxiliary price streams add orthogonal noise without directional reverse-diffusion guidance. In contrast, recurrent autoencoders (GRU-AE: 0.882 AUROC; LSTM-AE: 0.859 AUROC) track diurnal cycles through hidden states. Their bottlenecks cannot compress abrupt price excursions. Sudden spikes produce sharp residual errors. Multi-hub GNN-AE achieves 0.985 AUROC. However, a paired bootstrap test against MV-LSTM yields a 95\\% confidence interval of $[-0.102, +0.281]$ (including zero). This confirms that regional telemetry drives detection gains rather than graph attention complexity alone. Bypassing the Stage 1 iForest yields comparable AUROC ($0.869 \\pm 0.041$ vs.\\ $0.882$). However, inference latency surges $3.2\\times$ ($1.14\\,\\text{ms} \\to 3.65\\,\\text{ms}$). The pre-filter thus serves as an efficient screening gate.

\\subsection{Why Tabular Q-Learning Outperforms Deep Neural Approximations}
DQN agents underperformed tabular controllers (\\$5,246--\\$5,931 vs.\\ \\$12,240) and heuristic baselines (\\$13,089). Heavy-tailed scarcity rewards induce gradient instability and value overestimation in neural approximators. Conversely, tabular Q-learning on discrete tuples $s=(p_z, a_{\\text{flag}}, s_{\\text{soc}})$ ($|\\mathcal{S}|=250$) converges strictly via Banach fixed-point contraction ($\\gamma = 0.95 < 1$). Conditioning states on recurrent alerts quadruples test profits from \\$3,090 to \\$11,957. It simultaneously reduces cross-seed standard deviation by 89.9\\% (a 99.0\\% variance reduction). Furthermore, anomaly states suppress exploratory cycling during narrow spreads ($\\le \\$15$/MWh). This cuts annual degradation by 37.3\\% (from 1,420 to 890 cycles).

\\subsection{Mechanisms of Defensive Failure Under Adaptive Cyber-Attacks}
Table~\\ref{tab:adv_detect} demonstrates that high statistical AUROC does not guarantee economic protection. Despite achieving 0.965 AUROC under adaptive attacks, defensive filtering caused net financial losses ($-24.0\\%$ to $-31.6\\%$, falling to $-58.3\\%$ in transfer tests). Asymmetric misclassification penalties explain this breakdown. A true positive saves \\$23.93 by suppressing synthetic spikes. However, a false alarm blocks discharge during authentic scarcity peaks. This incurs opportunity losses between \\$64.28 and \\$240.35 per event. Because adaptive raised-cosine attacks mimic genuine morning load ramps, the required break-even precision rises to $p^* = 0.898$. The classifier operates at precision $p=0.765$. Because operating precision falls below $p^*$, false-alarm penalties overwhelm mitigation benefits. In wholesale power markets, unmitigated exposure to subtle attacks can be financially preferable to over-filtering real price excursions.

\\subsection{Sub-Hourly Scalability and Real-Time Grid Latency}
Benchmarking across 10,000 cycles confirms an end-to-end latency of 1.72\\,ms (3.58\\,ms for a 5-seed ensemble). This overhead represents 0.0012\\% of a CAISO 5-minute dispatch window. Feature extraction requires 0.38\\,ms, GRU-AE inference takes 1.14\\,ms, XGBoost takes 0.18\\,ms, and table lookup takes $<0.02$\\,ms. On uncorrupted settlement telemetry, continuous filtering incurs a 1.8\\% profit loss. This penalty reflects the baseline cost of online cyber insurance under nominal grid conditions.

\\subsection{Practical Limitations and Threats to Validity}
Three operational limitations warrant mention:
(1) \\textbf{Degradation Modeling:} Linear throughput wear ($c_{\\text{deg}} = \\$2.50$/MWh)~\\cite{Xu_BESS_Degradation} accounts for cumulative cycling. However, it omits non-linear electro-thermal fatigue, depth-of-discharge effects, and temperature dynamics.
(2) \\textbf{Market Scope:} Validation focuses on CAISO nodal settlements. Settlement rules and reserve products differ across the Electric Reliability Council of Texas (ERCOT) and PJM Interconnection (PJM).
(3) \\textbf{Price-Taker Assumption:} The asset is modeled as a 10\\,MW / 10\\,MWh price-taker. Larger utility fleets require bi-level equilibrium bidding models to address price-maker feedback."""

assert old_sec6 in text, "old_sec6 not found"
text = text.replace(old_sec6, new_sec6)

# 8. Section VII (Conclusion)
old_sec7 = """Wholesale battery energy storage systems face a critical operational trade-off between capturing rare, high-value price spikes during grid scarcity and safeguarding dispatch controllers against telemetry corruption or malicious spoofing. To resolve this challenge without relying on price clairvoyance, this paper developed an end-to-end causal dispatch architecture that integrates unsupervised recurrent autoencoders, tabular Q-learning, and an asymmetric-risk defense classifier for merchant energy arbitrage and ancillary service co-optimization. Across 32,832 continuous settlement hours from CAISO, the recurrent autoencoder achieved an anomaly detection AUROC of 0.882 (and 0.985 for multi-hub spatial graphs), substantially outperforming Gaussian generative baselines. Integrating autoencoder alerts into tabular Q-learning quadrupled test arbitrage profits from \$3,090 to \$11,957, slashed cross-seed policy variance by 99.0\%, and reduced physical battery throughput degradation by 37.3\%. Under adversarial evaluation, the defense filter recovered 71.6\% of revenue under naive spoofing, but incurred net economic losses down to $-58.3\%$ under ramp-aligned adaptive attacks due to high false-alarm penalties. The primary scientific contribution is the derivation of the theoretical break-even precision metric ($p^*$), which formally establishes that extreme price excursions must be treated as asymmetric operational opportunities rather than blind security threats, demonstrating that cyber-physical filters cannot be evaluated by statistical accuracy alone. With an end-to-end computational latency of 1.72\,ms per dispatch step---representing only 0.0012\% of a 5-minute CAISO market clearing window---and a 44.6\% revenue uplift from reserve co-optimization, the framework provides an immediately deployable, risk-sensitive operating blueprint for merchant storage operators. Future research directions will extend this architecture to incorporate non-linear rainflow electrochemical degradation models, evaluate policy transferability across ERCOT and PJM market designs, and formulate strategic bi-level equilibrium bidding for price-maker storage fleets."""

new_sec7 = """Wholesale merchant storage faces an essential trade-off between monetizing rare scarcity spikes and mitigating cyber-telemetry corruption. This paper presented a causal dispatch architecture combining unsupervised recurrent autoencoders, tabular Q-learning, and asymmetric defensive filtering without price clairvoyance. Across 32,832 continuous settlement hours from CAISO, GRU-AE achieved 0.882 AUROC (0.985 for multi-hub spatial graphs). Anomaly conditioning quadrupled tabular Q-learning returns from \\$3,090 to \\$11,957. It reduced cross-seed policy variance by 99.0\\% and lowered physical battery throughput degradation by 37.3\\%. Under adversarial evaluation, defensive filtering recovered 71.6\\% of lost revenue under naive spoofing. However, it incurred negative recovery (down to $-58.3\\%$) against adaptive attacks due to severe false-alarm penalties. The derived break-even precision metric ($p^*$) proves that cyber-physical filters must be evaluated by net cash flow rather than classification accuracy alone. With 1.72\\,ms execution latency and a 44.6\\% revenue uplift from reserve co-optimization, this framework offers a practical blueprint for merchant storage operators. Future work will incorporate non-linear rainflow degradation models, multi-market validation across ERCOT and PJM, and strategic equilibrium bidding for price-maker storage fleets."""

assert old_sec7 in text, "old_sec7 not found"
text = text.replace(old_sec7, new_sec7)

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

# Write out
with open('paper/test_shorten_all.tex', 'w', encoding='utf-8') as f:
    f.write(text)

print("Saved paper/test_shorten_all.tex successfully")

res = subprocess.run(['.\\tectonic.exe', 'paper\\test_shorten_all.tex'], capture_output=True, text=True)
print('Tectonic exit:', res.returncode)
if res.returncode == 0:
    r = pypdf.PdfReader('paper/test_shorten_all.pdf')
    print('TOTAL PAGES:', len(r.pages))
    for i, p in enumerate(r.pages, 1):
        lines = p.extract_text().splitlines()
        print(f'Page {i}: {len(lines)} lines | len={len(p.extract_text())}')
else:
    print('Tectonic error:\n', res.stderr[:500])
