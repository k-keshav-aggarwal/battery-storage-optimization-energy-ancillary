import re
import subprocess
import pypdf

with open("paper/FINAL.tex", "r", encoding="utf-8") as f:
    text = f.read()

# 1. Figure widths
text = text.replace(r"\includegraphics[width=0.60\columnwidth]{clean_soc.png}", r"\includegraphics[width=0.52\columnwidth]{clean_soc.png}")
text = text.replace(r"\includegraphics[width=0.66\textwidth]{architecture.png}", r"\includegraphics[width=0.60\textwidth]{architecture.png}")
text = text.replace(r"\includegraphics[width=0.58\columnwidth]{roc_curves.png}", r"\includegraphics[width=0.48\columnwidth]{roc_curves.png}")
text = text.replace(r"\includegraphics[width=0.64\columnwidth]{test_timeline.png}", r"\includegraphics[width=0.52\columnwidth]{test_timeline.png}")
text = text.replace(r"\includegraphics[width=0.64\textwidth]{profit_comparison.png}", r"\includegraphics[width=0.58\textwidth]{profit_comparison.png}")
text = text.replace(r"\includegraphics[width=0.64\columnwidth]{breakeven_tradeoff.png}", r"\includegraphics[width=0.50\columnwidth]{breakeven_tradeoff.png}")
text = text.replace(r"\includegraphics[width=0.56\columnwidth]{transfer_heatmap.png}", r"\includegraphics[width=0.46\columnwidth]{transfer_heatmap.png}")

# 2. Reference font
text = text.replace(r"\footnotesize" + "\n" + r"\bibliographystyle{IEEEtran}", r"\scriptsize" + "\n" + r"\setlength{\itemsep}{0pt plus 0.5pt}" + "\n" + r"\bibliographystyle{IEEEtran}")

# 3. Move Fig 5 (profit_comparison) earlier:
# Currently it is after Table II (or after line 349).
# Let's extract the figure block for profit_comparison
fig5_pat = r"(\\begin\{figure\*\}\[!t\].*?profit_comparison\.png.*?\\end\{figure\*\})"
m5 = re.search(fig5_pat, text, re.DOTALL)
if m5:
    fig5_block = m5.group(1)
    text = text.replace(fig5_block, "")
    # Place it before Section IV-B or before Table II
    # Let's find Section IV-B
    target_sec = r"\subsection{Arbitrage Performance and Controller State Feature Ablation}"
    text = text.replace(target_sec, fig5_block + "\n\n" + target_sec)
    print("Moved Fig 5 before Section IV-B")

# Write to test_fit.tex
with open("paper/test_fit.tex", "w", encoding="utf-8") as f:
    f.write(text)

print("Compiling test_fit.tex...")
res = subprocess.run([".\\tectonic.exe", "paper\\test_fit.tex"], capture_output=True, text=True)
if res.returncode != 0:
    print("Compilation failed:")
    print(res.stderr[:500])
    print(res.stdout[:500])
else:
    reader = pypdf.PdfReader("paper/test_fit.pdf")
    print(f"SUCCESS! Total pages: {len(reader.pages)}")
    for i, p in enumerate(reader.pages):
        lines = [l.strip() for l in p.extract_text().split("\n") if l.strip()]
        top = lines[0] if lines else ""
        bot = lines[-1] if lines else ""
        print(f"Page {i+1}: top='{top[:50]}' bot='{bot[:50]}'")
