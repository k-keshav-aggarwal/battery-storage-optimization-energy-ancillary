with open('paper/FINAL.tex', encoding='utf-8') as f:
    lines = f.readlines()

for i, l in enumerate(lines, 1):
    # Print lines in Section I, II, III, IV, V, VI, VII that might have abbreviations
    if any(k in l for k in ['BESS', 'CAISO', 'DAM', 'RTM', 'FMM', 'RTD', 'PCC', 'DRL', 'MPC', 'MILP', 'RL', 'FDI', 'GRU', 'VAE', 'DDPM', 'USAD', 'SoC', 'EFC', 'AUROC', 'DQN', 'DST']):
        print(f"L{i}: {l.strip()[:110]}")

