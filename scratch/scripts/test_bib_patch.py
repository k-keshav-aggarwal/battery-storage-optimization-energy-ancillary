import subprocess
import pypdf

with open('paper/test_optA.tex', 'r', encoding='utf-8') as f:
    text = f.read()

patch = r'''
\makeatletter
\def\thebibliography#1{\section*{\refname}\addcontentsline{toc}{section}{\refname}\scriptsize\vskip 0.1\baselineskip plus 0.1\baselineskip minus 0.1\baselineskip\list{\@biblabel{\@arabic\c@enumiv}}{\settowidth\labelwidth{\@biblabel{#1}}\leftmargin\labelwidth\advance\leftmargin\labelsep\relax\itemsep -0.5pt\relax\parsep 0pt\relax\usecounter{enumiv}\let\p@enumiv\@empty\renewcommand\theenumiv{\@arabic\c@enumiv}}\let\@IEEElatexbibitem\bibitem\def\bibitem{\@IEEEbibitemprefix\@IEEElatexbibitem}\def\newblock{\hskip .11em plus .33em minus .07em}\sloppy\clubpenalty4000\widowpenalty4000\interlinepenalty500\sfcode`\.=1000\relax}
\makeatother
'''

text = text.replace(r'\begin{document}', patch + '\n' + r'\begin{document}')

with open('paper/test_bib_patch.tex', 'w', encoding='utf-8') as f:
    f.write(text)

res = subprocess.run(['.\\tectonic.exe', 'paper/test_bib_patch.tex'], capture_output=True, text=True)
print('Tectonic exit:', res.returncode)
if res.returncode == 0:
    r = pypdf.PdfReader('paper/test_bib_patch.pdf')
    print('Total pages:', len(r.pages))
    for i, p in enumerate(r.pages):
        print(f'Page {i+1}: {len(p.extract_text())} chars')
else:
    print('Error:', res.stderr[-500:])
