import re

with open('paper/FINAL.tex', encoding='utf-8') as f:
    lines = f.readlines()

text = "".join(lines)

# All potential acronyms:
terms = [
    'BESS', 'CAISO', 'DAM', 'RTM', 'FMM', 'RTD', 'PCC', 'DRL', 'MPC', 'MILP',
    'LP', 'RL', 'FDI', 'GRU', 'AE', 'GRU-AE', 'LSTM-AE', 'GNN-AE', 'MV-LSTM',
    'iForest', 'VAE', 'DDPM', 'USAD', 'LOF', 'CDF', 'SoC', 'EFC', 'EFCs',
    'AUROC', 'ROC', 'FPR', 'TPR', 'RMSE', 'SD', 'PnL', 'AS', 'DQN', 'OASIS',
    'ERCOT', 'PJM', 'XGBoost', 'GAT'
]

for t in terms:
    matches = []
    for idx, l in enumerate(lines, 1):
        if re.search(r'\b' + re.escape(t) + r'\b', l):
            matches.append((idx, l.strip()[:100]))
    print(f"=== {t} ({len(matches)} occurrences) ===")
    for idx, snippet in matches[:10]:
        print(f"  L{idx}: {snippet}")

