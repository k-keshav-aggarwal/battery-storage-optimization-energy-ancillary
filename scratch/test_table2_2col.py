import re
import subprocess
import pypdf

with open('paper/test_optA.tex', 'r', encoding='utf-8') as f:
    text = f.read()

# Let's replace Table 2 with a 2-column wide table (table*)
old_tab2 = """\\begin{table}[!t]
\\centering
\\caption{Arbitrage Earnings and Controller State Feature Ablation}
\\label{tab:economics}
\\scriptsize
\\renewcommand{\\arraystretch}{0.92}
\\setlength{\\tabcolsep}{1.5pt}
\\begin{tabularx}{\\columnwidth}{>{\\raggedright\\arraybackslash}Xcc}
\\toprule
\\textbf{Strategy / State Tuple} & \\shortstack{\\textbf{Test}\\\\\\textbf{Profit (\\$)}} & \\shortstack{\\textbf{Validation}\\\\\\textbf{Profit (\\$)}} \\\\
\\midrule
Clairvoyant LP (Oracle) & \\$16,840 & \\$48,250 \\\\
Causal Rolling LP (24h) & \\$12,410 & \\$28,950 \\\\
Heuristic: No Signal & \\$13,085 & \\$30,197 \\\\
Heuristic: With Signal & \\$13,089 & \\$30,762 \\\\
Spread Trading (Trades, Win\\%) & \\$487 (68, 76.5\\%) & \\$565 (84) \\\\
\\midrule
\\multicolumn{3}{l}{\\emph{Tabular Q-Learning Controller Ablation (Seeds 0--4)}} \\\\
Unconditioned $(p_z, s_{\\text{soc}})$ & \\$3,090 $\\pm$ \\$3,905 & \\$23,451 $\\pm$ \\$3,180 \\\\
+ Rolling Vol. $(p_z, \\sigma_{24}, s_{\\text{soc}})$ & \\$6,420 $\\pm$ \\$2,110 & \\$26,140 $\\pm$ \\$2,350 \\\\
+ iForest $(p_z, a_{\\text{iso}}, s_{\\text{soc}})$ & \\$8,140 $\\pm$ \\$1,450 & \\$29,420 $\\pm$ \\$1,890 \\\\
+ LSTM-AE Signal & \\$11,957 $\\pm$ \\$393 & \\$35,567 $\\pm$ \\$3,658 \\\\
\\textbf{+ GRU-AE Signal (Proposed)} & \\textbf{\\$12,240 $\\pm$ \\$345} & \\textbf{\\$35,890 $\\pm$ \\$3,410} \\\\
\\textbf{+ GNN-AE Spatial Signal} & \\textbf{\\$12,810 $\\pm$ \\$280} & -- \\\\
Deep Q-Network (No / With) & \\$5,931 / \\$5,246 & -- \\\\
\\bottomrule
\\end{tabularx}
\\vspace{1pt}
{\\raggedright \\scriptsize \\textbf{Notes:} Values reported as $\\text{mean} \\pm \\text{std}$ across 5 random seeds (Seeds 0--4).\\par}
\\end{table}"""

new_tab2_wide = """\\begin{table*}[!t]
\\centering
\\caption{Arbitrage Earnings and Controller State Feature Ablation}
\\label{tab:economics}
\\scriptsize
\\renewcommand{\\arraystretch}{0.94}
\\setlength{\\tabcolsep}{3.5pt}
\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lcc|lcc@{}}
\\toprule
\\textbf{Trading Strategy / Benchmark} & \\shortstack{\\textbf{Primary Test}\\\\\\textbf{Profit (\\$)}} & \\shortstack{\\textbf{Validation}\\\\\\textbf{Profit (\\$)}} & \\textbf{Tabular Q-Learning Controller Ablation} & \\shortstack{\\textbf{Primary Test}\\\\\\textbf{Profit (\\$)}} & \\shortstack{\\textbf{Validation}\\\\\\textbf{Profit (\\$)}} \\\\
\\midrule
Clairvoyant LP Upper Bound (Oracle) & \\$16,840 & \\$48,250 & Unconditioned Baseline $(p_z, s_{\\text{soc}})$ & \\$3,090 $\\pm$ \\$3,905 & \\$23,451 $\\pm$ \\$3,180 \\\\
Causal Rolling LP (24h Persistence) & \\$12,410 & \\$28,950 & + Price + Rolling Volatility $(p_z, \\sigma_{24}, s_{\\text{soc}})$ & \\$6,420 $\\pm$ \\$2,110 & \\$26,140 $\\pm$ \\$2,350 \\\\
Heuristic Dispatch: Without Signal & \\$13,085 & \\$30,197 & + iForest Pre-filter Signal $(p_z, a_{\\text{iso}}, s_{\\text{soc}})$ & \\$8,140 $\\pm$ \\$1,450 & \\$29,420 $\\pm$ \\$1,890 \\\\
Heuristic Dispatch: With Signal & \\$13,089 & \\$30,762 & + LSTM-AE Anomaly Signal & \\$11,957 $\\pm$ \\$393 & \\$35,567 $\\pm$ \\$3,658 \\\\
Directional Spread Arbitrage (Trades, Win\\%) & \\$487 (68, 76.5\\%) & \\$565 (84) & \\textbf{+ GRU-AE Signal (Proposed Single-Node)} & \\textbf{\\$12,240 $\\pm$ \\$345} & \\textbf{\\$35,890 $\\pm$ \\$3,410} \\\\
-- & -- & -- & \\textbf{+ GNN-AE Multi-Hub Spatial Signal} & \\textbf{\\$12,810 $\\pm$ \\$280} & -- \\\\
-- & -- & -- & Deep Q-Network (Without / With Signal) & \\$5,931 / \\$5,246 & -- \\\\
\\bottomrule
\\end{tabular*}
\\vspace{1pt}
{\\raggedright \\scriptsize \\textbf{Notes:} Values reported as $\\text{mean} \\pm \\text{std}$ across 5 random seeds (Seeds 0--4).\\par}
\\end{table*}"""

assert old_tab2 in text, "old_tab2 not found"
text_wide = text.replace(old_tab2, new_tab2_wide)

with open('paper/test_wide.tex', 'w', encoding='utf-8') as f:
    f.write(text_wide)

res = subprocess.run(['.\\tectonic.exe', 'paper/test_wide.tex'], capture_output=True, text=True)
print('Tectonic exit:', res.returncode)
if res.returncode == 0:
    r = pypdf.PdfReader('paper/test_wide.pdf')
    print('Total pages:', len(r.pages))
    for i, p in enumerate(r.pages):
        print(f'Page {i+1}: {len(p.extract_text())} chars')
else:
    print('Error:', res.stderr[-500:])
