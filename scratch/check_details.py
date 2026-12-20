import re

with open('paper/FINAL.tex', encoding='utf-8') as f:
    lines = f.readlines()

text = "".join(lines)

abstract_match = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', text, re.DOTALL)
abstract_text = abstract_match.group(1) if abstract_match else ''

body_match = re.search(r'\\section\{Introduction\}(.*)\\end\{document\}', text, re.DOTALL)
body_text = body_match.group(1) if body_match else ''

print("=== CHECKING EVERY POTENTIAL ABBREVIATION ===")

# Let's list known acronyms and investigate their definitions and usages
acronyms = [
    'BESS', 'CAISO', 'LMP', 'LMPs', 'DAM', 'RTM', 'FMM', 'RTD', 'PCC', 'DRL',
    'LP', 'MILP', 'MPC', 'RL', 'FDI', 'GRU', 'AE', 'GRU-AE', 'LSTM-AE', 'GNN-AE',
    'MV-LSTM', 'iForest', 'VAE', 'DDPM', 'USAD', 'LOF', 'CDF', 'SoC', 'SOC',
    'EFC', 'EFCs', 'AUROC', 'ROC', 'FPR', 'TPR', 'RMSE', 'SD', 'PnL', 'AS',
    'MW', 'MWh', 'DST', 'XGBoost', 'FP', 'TP', 'ERCOT', 'PJM', 'DQN', 'OASIS'
]

for ac in acronyms:
    # occurrences in abstract
    in_abs = len(re.findall(r'\b' + re.escape(ac) + r'\b', abstract_text))
    # occurrences in body
    in_body = len(re.findall(r'\b' + re.escape(ac) + r'\b', body_text))
    # lines in body where it appears
    body_lines = [i+1 for i, l in enumerate(lines) if re.search(r'\b' + re.escape(ac) + r'\b', l) and i >= 50]
    print(f"{ac:<10} | Abstract: {in_abs:<2} | Body: {in_body:<2} | Body lines: {body_lines[:8]}")

