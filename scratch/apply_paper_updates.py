import re
import subprocess
import pypdf

with open('paper/FINAL.tex', 'r', encoding='utf-8') as f:
    text = f.read()

# 1. New Abstract
abs_start = text.find(r'\begin{abstract}')
abs_end = text.find(r'\end{abstract}') + len(r'\end{abstract}')
assert abs_start != -1 and abs_end != -1, "Abstract not found"

new_abs = r'''\begin{abstract}
Wholesale battery energy storage systems (BESS) capture the vast majority of their annual merchant revenue during rare grid scarcity events; however, dispatching into these high-volatility hours introduces severe cyber-physical and algorithmic vulnerabilities. On one hand, automated utility security filters frequently misclassify authentic price spikes as telemetry anomalies or cyberattacks, mistakenly suppressing battery discharge and forfeiting critical peak revenue. On the other hand, malicious price spoofing can induce premature battery depletion before actual scarcity occurs, while conventional deep reinforcement learning dispatchers diverge under heavy-tailed power market distributions. To resolve these linked challenges without relying on future price foresight, this paper proposes an online causal dispatch framework that unifies unsupervised recurrent autoencoders, provably convergent tabular Q-learning, and asymmetric-risk defensive filtering. The architecture conditions a compact discrete state abstraction on real-time autoencoder reconstruction residuals, ensuring strict Bellman contraction convergence and shielding policy optimization from volatile price spikes. To address the extreme financial disparity between missed detections and false alarms, we further derive an economic break-even precision metric ($p^*$) that governs defensive thresholding. Validated over 32,832 continuous settlement hours (2023--2026) from the California Independent System Operator (CAISO) across three transmission hubs under naive, sinusoidal, and ramp-aligned adaptive cyberattacks, the recurrent autoencoder attains an Area Under the Receiver Operating Characteristic (AUROC) of 0.882 (0.985 for multi-hub Graph Neural Networks). Integrating these anomaly signals quadruples tabular Q-learning returns from \$3,090 to \$11,957 while reducing cross-seed policy variance by 99.0\% and battery degradation by 37.3\%. Under adversarial spoofing, the defense filter reclaims 71.6\% of lost profits against naive attacks, yet incurs negative recovery (down to $-58.3\%$) under adaptive attacks because false-alarm suppression forfeits legitimate price spikes at $-\$64.28$ to $-\$240.35$ per event. These findings demonstrate that cyber-physical defenses in electricity markets must be assessed by net operating cash flow rather than statistical accuracy alone.
\end{abstract}'''

text = text[:abs_start] + new_abs + text[abs_end:]

# 2. Section V-A split
p_5a_start = text.find("Decision thresholds were calibrated on validation data")
p_5a_end = text.find(r"\begin{figure}[!t]" + "\n" + r"\centering" + "\n" + r"\includegraphics[width=0.64\columnwidth]{roc_curves.png}")
assert p_5a_start != -1 and p_5a_end != -1, "Sec 5-A not found"

new_5a = r'''Threshold calibration and receiver operating characteristic curves across the tested detector architectures are presented in Fig.~\ref{fig:roc}. Decision thresholds were calibrated on validation data using $F_1$ scores and realized trading returns. Extreme class imbalance (2.6\% anomaly prevalence) severely degrades precision under symmetric $F_1$ tuning, yielding baseline precisions of 0.110 for GRU-AE and 0.073 for LSTM-AE. Reorienting calibration toward merchant arbitrage returns elevates GRU-AE precision to 24.6\%, expanding test arbitrage returns to \$12,480 (compared to \$11,410 under unweighted $F_1$). Among single-hub architectures, GRU-AE attains the highest detection performance with an AUROC of 0.776 $\pm$ 0.237 across individual seeds and 0.882 for the 5-seed ensemble, outperforming LSTM-AE (0.859), iForest (0.624), Diffusion (0.631), and VAE (0.576). Incorporating multi-hub spatial connectivity via GNN-AE achieves an ensemble AUROC of 0.985, surpassing MV-LSTM (0.926).

Temporal anomaly detection characteristics across out-of-sample test settlement hours are illustrated in Fig.~\ref{fig:timeline}. Over the 6-month continuous evaluation window on CAISO SP15 telemetry, the recurrent sequence model successfully isolates reference scarcity hours while maintaining a tight false-alert budget. As highlighted during the August 2025 heatwave spikes, the autoencoder reacts instantaneously to abrupt price excursions without generating spurious alarms during normal diurnal load fluctuations.'''

text = text[:p_5a_start] + new_5a + "\n\n" + text[p_5a_end:]

# 3. Section V-B split
p_5b_start = text.find(r"Table~\ref{tab:economics} and Fig.~\ref{fig:profit}")
p_5b_end = text.find(r"\subsection{Battery Cycling Degradation and Per-Detector Economics}")
assert p_5b_start != -1 and p_5b_end != -1, "Sec 5-B not found"

new_5b = r'''Arbitrage earnings and state representation ablations across trading strategies are reported in Table~\ref{tab:economics}. The unconditioned tabular Q-learning baseline achieves only \$3,090 $\pm$ \$3,905 on the Primary Test window due to exploratory chatter across uninformative state bins. Augmenting state features with rolling price volatility and iForest pre-filtering progressively improves returns to \$6,420 and \$8,140. Conditioning discrete states directly on recurrent autoencoder signals achieves the most substantial gains, driving test profits to \$11,957 $\pm$ \$393 for LSTM-AE and \$12,240 $\pm$ \$345 for GRU-AE. Furthermore, the spatial multi-hub GNN-AE captures \$12,810 $\pm$ \$280, recovering 76.1\% of the clairvoyant linear programming upper bound (\$16,840) under causal zero-foresight operation.

Cumulative trading returns and policy variance dynamics are depicted in Fig.~\ref{fig:profit}. Recurrent anomaly alerts eliminate exploratory chatter and steady the trajectory of realized arbitrage cash flows across evaluation seeds. Specifically, recurrent conditioning drops cross-seed standard deviation by 89.9\% (a 99.0\% variance reduction), insulating merchant revenue from heavy-tailed price volatility. In parallel, directional spread trading confirms high alert fidelity, securing consistent win rates exceeding 75\% across the testing horizon.'''

text = text[:p_5b_start] + new_5b + "\n\n" + text[p_5b_end:]

# 4. Section V-F split
p_5f_start = text.find(r"Table~\ref{tab:breakeven} and Fig.~\ref{fig:breakeven}")
p_5f_end = text.find(r"\subsection{Cross-Attack Generalization and Transfer Performance}")
assert p_5f_start != -1 and p_5f_end != -1, "Sec 5-F not found"

new_5f = r'''Economic break-even metrics evaluated across defense mechanisms are summarized in Table~\ref{tab:breakeven}. The learned machine-learning classifier operates at a precision of $p = 0.765$, successfully exceeding its cross-run break-even threshold of $\bar{p}^* = 0.611$. At this operating point, each true positive saves \$23.93 by preventing premature discharge on spoofed spikes, whereas false positives forfeit an average of $-\$64.28$ per suppressed authentic peak. In contrast, the simple robust-z heuristic incurs severe false-alarm penalties averaging $-\$240.35$ per event, elevating its required break-even precision to $p^* = 0.928$ and far outstripping its actual operating precision ($0.757$).

The resulting financial trade-offs are illustrated in Fig.~\ref{fig:breakeven}. Plotting net cash flow against precision demonstrates that any classifier operating below its designated break-even threshold $p^*$ generates net economic losses due to the extreme penalty asymmetry between false alarms and true positives. The learned classifier maintains positive expected value across operational test conditions, whereas the threshold rule collapses into substantial negative cash flow due to excessive peak suppression.'''

text = text[:p_5f_start] + new_5f + "\n\n" + text[p_5f_end:]

# 5. Section V-G split
p_5g_start = text.find(r"Table~\ref{tab:transfer} and Fig.~\ref{fig:transfer}")
p_5g_end = text.find(r"\section{Discussion, Practical Implications, and Limitations}")
assert p_5g_start != -1 and p_5g_end != -1, "Sec 5-G not found"

new_5g = r'''Cross-attack generalization performance across source and target threat models is reported in Table~\ref{tab:transfer}. While detection AUROC appears resilient across unseen dynamics ($\ge 0.856$), economic recovery reveals severe vulnerabilities. In particular, classifiers trained solely on naive pulse attacks exhibit degraded recall ($0.411$) and suffer a $-58.3\%$ economic recovery penalty when deployed against stealthy adaptive profiles. Conversely, multi-threat training across composite profiles restores defensive generalization, raising naive recovery to $+49.0\%$ and mitigating losses under unseen attack variants.

The structural discrepancy between statistical detection and economic performance is visualized in the transfer matrices of Fig.~\ref{fig:transfer}. Although the detection AUROC heatmap exhibits uniformly high scores across all source-target pairs, the economic recovery heatmap displays steep negative values when single-threat models encounter adaptive attacks. This divergence underscores that standard cyber-telemetry evaluation metrics mask severe financial exposure in merchant market operations.'''

text = text[:p_5g_start] + new_5g + "\n\n" + text[p_5g_end:]

# 6. Dangling Table ref in Section VI-A
old_6a = r"Table~\ref{tab:detector_results} reveals a fundamental rift"
new_6a = r"Comparative evaluation across detector architectures reveals a fundamental rift"
assert old_6a in text, "old_6a not found"
text = text.replace(old_6a, new_6a, 1)

# Write back to paper/FINAL.tex
with open('paper/FINAL.tex', 'w', encoding='utf-8') as f:
    f.write(text)

print("Saved paper/FINAL.tex")
