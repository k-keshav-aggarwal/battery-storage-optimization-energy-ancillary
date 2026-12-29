import re
from collections import defaultdict

with open('paper/FINAL.tex', encoding='utf-8') as f:
    text = f.read()

abstract_match = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', text, re.DOTALL)
abstract_text = abstract_match.group(1) if abstract_match else ''

body_match = re.search(r'\\section\{Introduction\}(.*)\\end\{document\}', text, re.DOTALL)
body_text = body_match.group(1) if body_match else ''

# Ignore bibliography / cites / labels / refs / URLs / math commands
clean_body = re.sub(r'\\cite\{[^}]*\}', '', body_text)
clean_body = re.sub(r'\\(?:eq)?ref\{[^}]*\}', '', clean_body)
clean_body = re.sub(r'\\label\{[^}]*\}', '', clean_body)
clean_body = re.sub(r'\\url\{[^}]*\}', '', clean_body)
clean_body = re.sub(r'https?://\S+', '', clean_body)
clean_body = re.sub(r'\\begin\{thebibliography\}.*?\\end\{thebibliography\}', '', clean_body, flags=re.DOTALL)
clean_body = re.sub(r'\\bibliography\{[^}]*\}', '', clean_body)

# Find all uppercase words / acronyms (length >= 2)
# e.g. BESS, LMP, CAISO, DAM, RTM, FMM, RTD, PCC, DRL, LP, MILP, MPC, GRU, AE, GNN, LSTM, VAE, DDPM, USAD, etc.
words = re.findall(r'\b[A-Z][A-Z0-9\-]+[A-Z0-9]\b|\b[A-Z][a-z]+[A-Z][A-Za-z]*\b', clean_body)

freq = defaultdict(int)
for w in words:
    # Filter out common LaTeX or non-acronym words like 'Table', 'Figure', 'Section' if any
    if w in ['IEEE', 'II', 'III', 'IV', 'VI', 'VII', 'VIII', 'IX', 'TABLE', 'NOTE', 'NOTES', 'LMP', 'LMPs']:
        pass
    freq[w] += 1

print("All potential acronyms in body and counts:")
for w, c in sorted(freq.items(), key=lambda x: -x[1]):
    print(f"{w:<15} : {c}")

