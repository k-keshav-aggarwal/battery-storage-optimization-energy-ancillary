import re
import subprocess
import pypdf

with open('paper/FINAL.tex', 'r', encoding='utf-8') as f:
    text = f.read()

# Let's test adjustments in text
# 1. Preamble spacing
text = re.sub(r'\\setlength\{\\textfloatsep\}\{.*?\}', r'\\setlength{\\textfloatsep}{2.5pt plus 1pt minus 1pt}', text)
text = re.sub(r'\\setlength\{\\floatsep\}\{.*?\}', r'\\setlength{\\floatsep}{2.5pt plus 1pt minus 1pt}', text)
text = re.sub(r'\\setlength\{\\intextsep\}\{.*?\}', r'\\setlength{\\intextsep}{2.5pt plus 1pt minus 1pt}', text)
text = re.sub(r'\\setlength\{\\dbltextfloatsep\}\{.*?\}', r'\\setlength{\\dbltextfloatsep}{2.5pt plus 1pt minus 1pt}', text)
text = re.sub(r'\\setlength\{\\dblfloatsep\}\{.*?\}', r'\\setlength{\\dblfloatsep}{2.5pt plus 1pt minus 1pt}', text)

# 2. Table arraystretches
text = text.replace(r'\renewcommand{\arraystretch}{1.15}', r'\renewcommand{\arraystretch}{1.04}')
text = text.replace(r'\renewcommand{\arraystretch}{1.1}', r'\renewcommand{\arraystretch}{1.02}')
text = text.replace(r'\renewcommand{\arraystretch}{1.08}', r'\renewcommand{\arraystretch}{1.00}')

# 3. Figure sizes
text = text.replace(r'\includegraphics[width=\columnwidth]{roc_curves.png}', r'\includegraphics[width=0.78\columnwidth]{roc_curves.png}')
text = text.replace(r'\includegraphics[width=\columnwidth]{clean_soc.png}', r'\includegraphics[width=0.88\columnwidth]{clean_soc.png}')
text = text.replace(r'\includegraphics[width=\columnwidth]{test_timeline.png}', r'\includegraphics[width=0.92\columnwidth]{test_timeline.png}')
text = text.replace(r'\includegraphics[width=\columnwidth]{breakeven_tradeoff.png}', r'\includegraphics[width=0.88\columnwidth]{breakeven_tradeoff.png}')
text = text.replace(r'\includegraphics[width=\columnwidth]{transfer_heatmap.png}', r'\includegraphics[width=0.88\columnwidth]{transfer_heatmap.png}')
text = text.replace(r'\includegraphics[width=\textwidth]{architecture.png}', r'\includegraphics[width=0.92\textwidth]{architecture.png}')
text = text.replace(r'\includegraphics[width=\textwidth]{profit_comparison.png}', r'\includegraphics[width=0.90\textwidth]{profit_comparison.png}')

with open('paper/test_fit.tex', 'w', encoding='utf-8') as f:
    f.write(text)

res = subprocess.run(['.\\tectonic.exe', 'paper\\test_fit.tex'], capture_output=True, text=True)
print('Tectonic exit code:', res.returncode)
if res.returncode == 0:
    r = pypdf.PdfReader('paper/test_fit.pdf')
    print('Total pages:', len(r.pages))
    last_page = r.pages[-1].extract_text()
    print('Last page lines:', len(last_page.splitlines()))
    print('Last page snippet:', last_page[:200])
else:
    print('Error:', res.stderr[-500:])
