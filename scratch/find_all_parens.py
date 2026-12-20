import re

with open('paper/FINAL.tex', encoding='utf-8') as f:
    lines = f.readlines()

# Search for all parentheses containing 2+ letters or capital letters
for i, line in enumerate(lines):
    # find (...)
    for m in re.finditer(r'\(([A-Za-z0-9\s\-–\+/]+)\)', line):
        content = m.group(1).strip()
        # check if it looks like an acronym definition, e.g. (BESS), (LMP), (RTM), (GRU-AE), etc.
        # or e.g. (F1-score), (Oracle), (Proposed), etc.
        # Let's print line number and context
        start = max(0, m.start() - 30)
        end = min(len(line), m.end() + 30)
        snippet = line[start:end].strip()
        # Filter out obvious math or citations or references like (1), (2), (a), (b), (i), (ii)
        if re.match(r'^[0-9ivxlcdm]+$', content, re.I) or content in ['a', 'b', 'c', 'd', 'e', 'f', 'h', 't', 'i', 'ii', 'iii', 'iv', 'v']:
            continue
        print(f"L{i+1}: ({content})  --->  {snippet}")

