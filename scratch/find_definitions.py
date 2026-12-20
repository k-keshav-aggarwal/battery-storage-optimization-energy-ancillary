import re

with open('paper/FINAL.tex', encoding='utf-8') as f:
    lines = f.readlines()

text = "".join(lines)

# Find every pattern of:
# "Full Words (ABBR)" or "words (ABBR)"
# in the document
definitions = []
for idx, line in enumerate(lines, 1):
    for m in re.finditer(r'([A-Za-z0-9\-]+(?:\s+[A-Za-z0-9\-]+){1,6})\s*\(([A-Z][A-Za-z0-9\-]+)\)', line):
        full_phrase = m.group(1)
        abbr = m.group(2)
        definitions.append((idx, full_phrase, abbr, line.strip()))

print("ALL DEFINITIONS FOUND:")
for idx, full_phrase, abbr, line in definitions:
    print(f"L{idx}: '{full_phrase}' -> ({abbr})")

