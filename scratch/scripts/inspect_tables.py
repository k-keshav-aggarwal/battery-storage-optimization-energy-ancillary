with open('paper/FINAL.tex', 'r', encoding='utf-8') as f:
    lines = f.readlines()

for idx, line in enumerate(lines, 1):
    if r'\begin{tabular' in line or r'\end{tabular' in line or r'\label{tab:' in line:
        print(f"Line {idx}: {line.strip()}")

