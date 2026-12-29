with open('paper/FINAL.tex', 'r', encoding='utf-8') as f:
    lines = f.readlines()

for i in [331, 362, 388]: # 0-indexed for lines 332, 363, 389
    if r'\end{tabular*}' in lines[i]:
        lines[i] = lines[i].replace(r'\end{tabular*}', r'\end{tabularx}')

with open('paper/FINAL.tex', 'w', encoding='utf-8') as f:
    f.writelines(lines)

print("Fixed tabularx ends!")
