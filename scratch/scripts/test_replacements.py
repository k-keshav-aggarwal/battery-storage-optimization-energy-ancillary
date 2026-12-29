import re

with open('paper/FINAL.tex', encoding='utf-8') as f:
    content = f.read()

# Let's define the replacements and verify they exist exactly once
replacements = [
    # 1. Abstract: BESS not used again in abstract, don't abbreviate it in abstract
    (
        r"The wholesale BESS need to ensure",
        r"Wholesale battery energy storage systems need to ensure"
    ),

    # 2. Section I (L57): CAISO and BESS first use in body, tell them once
    (
        r"In CAISO, excess supply due to solar energy at midday drives down locational marginal prices (LMPs) into the zone of negativity; however, the rapid increase in demand caused by afternoon solar energy causes evening price spikes. BESS earn from this through arbitrage",
        r"In the California Independent System Operator (CAISO) market, excess supply due to solar energy at midday drives down locational marginal prices (LMPs) into the zone of negativity; however, the rapid increase in demand caused by afternoon solar energy causes evening price spikes. Battery energy storage systems (BESS) earn from this through arbitrage"
    ),

    # 3. Section I (L61): FDI first use in body, tell it once
    (
        r"between true scarcity peaks and cyberattacks on FDI or faulty sensors",
        r"between true scarcity peaks and cyberattacks such as false data injection (FDI) or faulty sensors"
    ),

    # 4. Section I (L63):
    # - RTM: not used again -> remove (RTM)
    # - FMM: not used again -> remove (FMM)
    # - RTD: used again -> tell once as real-time dispatch (RTD)
    # - PCC: not used again -> remove (PCC)
    # - SoC: tell once as state-of-charge (SoC)
    # - LP: tell once as rolling linear programming (LP)
    # - DRL: not used again -> deep reinforcement learning
    (
        r"In the CAISO system, the Day-Ahead Market (DAM) provides hourly bindings for various trading zones, whereas Real-Time Market (RTM) settlements handle deviations for 15-minute (FMM) and 5-minute (RTD) intervals. At the point of common coupling (PCC), inverters switch between AC and DC power, having round-trip efficiency $\eta_{\text{rt}}$ with constraints on power clipping at feasible values based on the power of the converter and the SoC of batteries. Current dispatch schemes do not cope with this problem, and rolling linear programming fails without good lookahead \cite{Shi_BESS_Coopt}, whereas DRL-based methods are unstable under LMP \cite{Mnih_DQN}.",
        r"In the CAISO system, the Day-Ahead Market (DAM) provides hourly bindings for various trading zones, whereas Real-Time Market settlements handle deviations for 15-minute and 5-minute real-time dispatch (RTD) intervals. At the point of common coupling, inverters switch between AC and DC power, having round-trip efficiency $\eta_{\text{rt}}$ with constraints on power clipping at feasible values based on the power of the converter and the state-of-charge (SoC) of batteries. Current dispatch schemes do not cope with this problem, and rolling linear programming (LP) fails without good lookahead \cite{Shi_BESS_Coopt}, whereas deep reinforcement learning methods are unstable under LMP \cite{Mnih_DQN}."
    ),

    # 5. Section I (L65): GRU-AE first use in body, tell it once
    (
        r"We present a system of a causal GRU-AE detector, contractive tabular Q-learning control, and break-even telemetry sanitization.",
        r"We present a system of a causal gated recurrent unit autoencoder (GRU-AE) detector, contractive tabular Q-learning control, and break-even telemetry sanitization."
    ),

    # 6. Section I (L70): tell candidate detector architectures once
    (
        r"using CDF-ranked GRU-AE reconstruction residuals as part of Q-learning states along with other detector alternatives such as LSTM-AE, GNN-AE, MV-LSTM, iForest, VAE, and DDPM.",
        r"using cumulative distribution function (CDF) ranked GRU-AE reconstruction residuals as part of Q-learning states along with other detector alternatives such as long short-term memory autoencoders (LSTM-AE), graph neural network autoencoders (GNN-AE), multivariate LSTM (MV-LSTM), isolation forest (iForest), variational autoencoders (VAE), and denoising diffusion probabilistic models (DDPM)."
    ),

    # 7. Section I (L71): EFCs first use in body, tell it once
    (
        r"decreases equivalent full cycles by 24.0\%,",
        r"decreases equivalent full cycles (EFCs) by 24.0\%,"
    ),

    # 8. Section II (L79): VAE and DDPM and GRU already told, use abbreviations (don't re-tell)
    (
        r"Unsupervised deep detectors include dual-encoder USAD~\cite{Audibert_USAD}, Variational Autoencoders (VAE)~\cite{VAE} whose Gaussian priors oversmooth sharp excursions, Denoising Diffusion Probabilistic Models (DDPM)~\cite{DDPM} requiring iterative denoising steps, and low-latency Gated Recurrent Units (GRU)~\cite{Cho_GRU} that track diurnal load structure cleanly.",
        r"Unsupervised deep detectors include dual-encoder USAD~\cite{Audibert_USAD}, VAEs~\cite{VAE} whose Gaussian priors oversmooth sharp excursions, DDPMs~\cite{DDPM} requiring iterative denoising steps, and low-latency gated recurrent units (GRUs)~\cite{Cho_GRU} that track diurnal load structure cleanly."
    ),

    # 9. Section II (L81):
    # - MPC: not used again -> remove (MPC)
    # - MILP: not used again -> remove MILP
    # - RL: not used again -> remove (RL)
    # - DQN: tell once
    (
        r"Model Predictive Control (MPC) and MILP/LP, under the assumption of short-term forecasting~\cite {Dvorkin_BESS_Coopt} on one hand, and Model-free Reinforcement Learning (RL)~\cite{RL_Dispatch, Sutton_RL}, whose heavy-tailed spiky rewards are disruptive to Deep-Q-Networks~\cite{Mnih_DQN, Chen_DRL_BESS}, constitute two separate domains of dispatching controller design.",
        r"Model Predictive Control and LP, under the assumption of short-term forecasting~\cite{Dvorkin_BESS_Coopt} on one hand, and model-free reinforcement learning~\cite{RL_Dispatch, Sutton_RL}, whose heavy-tailed spiky rewards are disruptive to Deep Q-Networks (DQN)~\cite{Mnih_DQN, Chen_DRL_BESS}, constitute two separate domains of dispatching controller design."
    ),

    # 10. Section III-A (L94-95): iForest already told, SoC already told
    (
        r"VAE, Isolation Forest, Local Outlier Factor, LSTM-AE, diffusion, and GNN-AE are considered baseline methods",
        r"VAE, iForest, Local Outlier Factor, LSTM-AE, DDPM, and GNN-AE are considered baseline methods"
    ),
    (
        r"and current state-of-charge of the battery ($s=(p_z,a_\text{flag},s_{\text{soc}})$)",
        r"and current SoC of the battery ($s=(p_z,a_\text{flag},s_{\text{soc}})$)"
    ),

    # 11. Section III-C (L139): AS first use in body, tell it once
    (
        r"alongside four ancillary reserve products.",
        r"alongside four ancillary service (AS) reserve products."
    ),

    # 12. Section III-E (L198): FP and TP first use in body, tell once
    (
        r"For controllers suffering peak-suppression FP cost ($v_{\text{FP}, i} < 0$) and TP gain from avoiding spoofing ($v_{\text{TP}, i} > 0$)—which was found systematically under the 24~h Rolling LP dispatch regime—the precision level for breaking even is:",
        r"For controllers suffering peak-suppression false-positive (FP) cost ($v_{\text{FP}, i} < 0$) and true-positive (TP) gain from avoiding spoofing ($v_{\text{TP}, i} > 0$)---which was found systematically under the 24~h Rolling LP dispatch regime---the precision level for breaking even is:"
    ),

    # 13. Section IV-B (L210): DST not used again, don't abbreviate it
    (
        r"missing as a result of 4 DST transitions (1 hour each);",
        r"missing as a result of four daylight saving time transitions (1 hour each);"
    ),

    # 14. Section IV-C (L231): iForest already told
    (
        r"standalone Isolation Forest baseline without label leakage.",
        r"standalone iForest baseline without label leakage."
    ),

    # 15. Section V (L245): ROC first use in body, tell it once
    (
        r"Fig.~\ref{fig:roc} displays ROC curves across candidate detector ensembles",
        r"Fig.~\ref{fig:roc} displays receiver operating characteristic (ROC) curves across candidate detector ensembles"
    ),

    # 16. Section V (L254): AUROC first use in body, tell it once; VAE already told, don't re-tell
    (
        r"both for GRU-AE ($0.978$ ensemble AUROC; $0.965 \pm 0.011$ single-seed average)",
        r"both for GRU-AE ($0.978$ ensemble area under the ROC curve (AUROC); $0.965 \pm 0.011$ single-seed average)"
    ),
    (
        r"the Variational Autoencoder (VAE) of AUROC 0.752 with 20.6\% precision, and the DDPM of AUROC 0.490.",
        r"the VAE of AUROC 0.752 with 20.6\% precision, and the DDPM of AUROC 0.490."
    ),

    # 17. Section V-B (Table III L323): DDPM already told, no need for "Diffusion (DDPM)"
    (
        r"Diffusion (DDPM) & \$18,070 & \$88 & 164, 52.4\% \\",
        r"DDPM & \$18,070 & \$88 & 164, 52.4\% \\"
    ),

    # 18. Section V-D (L359): TP and FP already told, use abbreviations
    (
        r"The classifier earns \$19.58/h from every true positive while losing $-\$16.41$/h from every false positive,",
        r"The classifier earns \$19.58/h from every TP while losing $-\$16.41$/h from every FP,"
    ),

    # 19. Section V-F (L423): Fix NaiveNaivedaptive
    (
        r"Although NaiveNaivedaptive achieves 0.931 AUROC",
        r"Although Naive-to-Adaptive achieves 0.931 AUROC"
    ),

    # 20. Section VI-A (L428): DDPM already told, don't re-tell; tell RMSE once
    (
        r"baseline error on test data (\$30.29/MWh RMSE versus \$19.48/MWh RMSE of GRU-AE) and hence limits anomaly separation to 0.752 AUROC. Diffusion process (DDPM) provides nearly random anomaly separation (AUROC=0.490) without using temporal conditioning.",
        r"baseline error on test data (\$30.29/MWh root-mean-square error (RMSE) versus \$19.48/MWh RMSE of GRU-AE) and hence limits anomaly separation to 0.752 AUROC. The DDPM baseline provides nearly random anomaly separation (AUROC=0.490) without using temporal conditioning."
    ),

    # 21. Section VI-B (L431): DQN already told, don't re-tell
    (
        r"The Deep Q-network return is reduced and unstable",
        r"The DQN return is reduced and unstable"
    ),
]

all_ok = True
for target, replacement in replacements:
    count = content.count(target)
    if count != 1:
        print(f"FAILED: target found {count} times:\n{target[:60]}...")
        all_ok = False
    else:
        print(f"OK: target found 1 time: {target[:40]}...")

print(f"\nAll checks passed: {all_ok}")

