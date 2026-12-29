import subprocess
import pypdf

with open("paper/FINAL.tex", "r", encoding="utf-8") as f:
    text = f.read()

# Exact replacement of Fig 5 block:
fig5_target = """\\begin{figure*}[!t]
\\centering
\\includegraphics[width=0.64\\textwidth]{profit_comparison.png}
\\caption{Cumulative arbitrage returns and trading win rates on the Primary Test Window: (a) Cumulative profits for heuristics, directional spread trading, and tabular Q-learning, showing quadrupled Q-learning earnings and an 89.9 percent standard deviation reduction; (b) Trade win rate trajectories.}
\\label{fig:profit}
\\end{figure*}"""

fig5_replacement = """\\begin{figure*}[!t]
\\centering
\\includegraphics[width=0.58\\textwidth]{profit_comparison.png}
\\caption{Cumulative arbitrage returns and trading win rates on the Primary Test Window: (a) Cumulative profits for heuristics, directional spread trading, and tabular Q-learning, showing quadrupled Q-learning earnings and an 89.9 percent standard deviation reduction; (b) Trade win rate trajectories.}
\\label{fig:profit}
\\end{figure*}"""

assert fig5_target in text, "fig5_target not found!"
text = text.replace(fig5_target, "")

# Target to insert fig5: right before \subsection{Arbitrage Performance and Controller State Feature Ablation}
sec4b = "\\subsection{Arbitrage Performance and Controller State Feature Ablation}"
assert sec4b in text, "sec4b not found!"
text = text.replace(sec4b, fig5_replacement + "\n\n" + sec4b)

# Adjust image widths
text = text.replace("width=0.60\\columnwidth]{clean_soc.png}", "width=0.52\\columnwidth]{clean_soc.png}")
text = text.replace("width=0.66\\textwidth]{architecture.png}", "width=0.60\\textwidth]{architecture.png}")
text = text.replace("width=0.58\\columnwidth]{roc_curves.png}", "width=0.48\\columnwidth]{roc_curves.png}")
text = text.replace("width=0.64\\columnwidth]{test_timeline.png}", "width=0.52\\columnwidth]{test_timeline.png}")
text = text.replace("width=0.64\\columnwidth]{breakeven_tradeoff.png}", "width=0.50\\columnwidth]{breakeven_tradeoff.png}")
text = text.replace("width=0.56\\columnwidth]{transfer_heatmap.png}", "width=0.46\\columnwidth]{transfer_heatmap.png}")

# Compact bibliography font to scriptsize with tight itemsep
old_bib = """\\begingroup
\\footnotesize
\\bibliographystyle{IEEEtran}
\\bibliography{references}
\\endgroup"""

new_bib = """\\begingroup
\\scriptsize
\\setlength{\\itemsep}{0pt plus 0.5pt}
\\bibliographystyle{IEEEtran}
\\bibliography{references}
\\endgroup"""

assert old_bib in text, "old_bib not found!"
text = text.replace(old_bib, new_bib)

with open("paper/test_fit.tex", "w", encoding="utf-8") as f:
    f.write(text)

print("Saved paper/test_fit.tex. Compiling with tectonic...")
res = subprocess.run([".\\tectonic.exe", "paper\\test_fit.tex"], capture_output=True, text=True)
if res.returncode != 0:
    print("FAILED:")
    print(res.stderr[:500])
    print(res.stdout[:500])
else:
    reader = pypdf.PdfReader("paper/test_fit.pdf")
    print(f"COMPILED! Total pages: {len(reader.pages)}")
    for i, p in enumerate(reader.pages):
        txt = p.extract_text()
        figs = [f for f in ['Fig. 1', 'Fig. 2', 'Fig. 3', 'Fig. 4', 'Fig. 5', 'Fig. 6', 'Fig. 7'] if f in txt]
        tabs = [t for t in ['TABLE I', 'TABLE II', 'TABLE III', 'TABLE IV', 'TABLE V', 'TABLE VI'] if t in txt]
        lines = [l.strip() for l in txt.split("\n") if l.strip()]
        top = lines[0] if lines else ""
        bot = lines[-1] if lines else ""
        print(f"Page {i+1} ({len(txt)} chars): top='{top[:40]}' bot='{bot[:40]}' | Figs={figs}, Tabs={tabs}")
