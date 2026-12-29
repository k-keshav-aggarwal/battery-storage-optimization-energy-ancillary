import re

with open('paper/FINAL.tex', encoding='utf-8') as f:
    text = f.read()

# Let's inspect all acronyms in the paper:
# 1. RTM: "whereas Real-Time Market (RTM) settlements" (L63)
# Is RTM used anywhere else?
print("RTM occurrences:", len(re.findall(r'\bRTM\b', text)))

# 2. FMM: "deviations for 15-minute (FMM) and 5-minute (RTD) intervals." (L63)
print("FMM occurrences:", len(re.findall(r'\bFMM\b', text)))

# 3. RTD: L63, L240, L441
print("RTD occurrences:", len(re.findall(r'\bRTD\b', text)))

# 4. PCC: "At the point of common coupling (PCC)" (L63)
print("PCC occurrences:", len(re.findall(r'\bPCC\b', text)))

# 5. DRL: "whereas DRL-based methods are unstable" (L63)
print("DRL occurrences:", len(re.findall(r'\bDRL\b', text)))

# 6. MPC: "Model Predictive Control (MPC)" (L81)
print("MPC occurrences:", len(re.findall(r'\bMPC\b', text)))

# 7. MILP: "and MILP/LP" (L81)
print("MILP occurrences:", len(re.findall(r'\bMILP\b', text)))

# 8. RL: "Model-free Reinforcement Learning (RL)" (L81)
print("RL occurrences:", len(re.findall(r'\bRL\b', text)))

# 9. VAE: L70, L79, L94, L231, L254, L308, L322, L428
print("VAE occurrences:", len(re.findall(r'\bVAE\b', text)))

# 10. DDPM: L70, L79, L254, L323, L428
print("DDPM occurrences:", len(re.findall(r'\bDDPM\b', text)))

# 11. GRU: L79 "Gated Recurrent Units (GRU)"
print("GRU occurrences (not GRU-AE):", len(re.findall(r'\bGRU\b', text)))

# 12. DAM: L63 "Day-Ahead Market (DAM)", L157, L210
print("DAM occurrences:", len(re.findall(r'\bDAM\b', text)))

# 13. LMPs / LMP: L57 "locational marginal prices (LMPs)"
print("LMP occurrences:", len(re.findall(r'\bLMP\b', text)))
print("LMPs occurrences:", len(re.findall(r'\bLMPs\b', text)))

# 14. BESS:
print("BESS occurrences:", len(re.findall(r'\bBESS\b', text)))

# 15. FDI:
print("FDI occurrences:", len(re.findall(r'\bFDI\b', text)))

# 16. SoC / state of charge:
print("SoC occurrences:", len(re.findall(r'\bSoC\b', text)))
print("state-of-charge occurrences:", len(re.findall(r'state-of-charge', text, re.I)))

# 17. EFC / EFCs / equivalent full cycles:
print("EFC occurrences:", len(re.findall(r'\bEFC\b', text)))
print("EFCs occurrences:", len(re.findall(r'\bEFCs\b', text)))
print("equivalent full cycles occurrences:", len(re.findall(r'equivalent full cycles', text, re.I)))

# 18. AUROC / ROC:
print("AUROC occurrences:", len(re.findall(r'\bAUROC\b', text)))
print("ROC occurrences:", len(re.findall(r'\bROC\b', text)))

# 19. FPR / TPR:
print("FPR occurrences:", len(re.findall(r'\bFPR\b', text)))

# 20. PnL:
print("PnL occurrences:", len(re.findall(r'\bPnL\b', text)))

# 21. DST:
print("DST occurrences:", len(re.findall(r'\bDST\b', text)))

# 22. PT:
print("PT occurrences:", len(re.findall(r'\bPT\b', text)))

# 23. USAD:
print("USAD occurrences:", len(re.findall(r'\bUSAD\b', text)))

