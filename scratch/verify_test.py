import re

with open('scratch/FINAL_test.tex', encoding='utf-8') as f:
    text = f.read()

abstract_match = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', text, re.DOTALL)
abstract_text = abstract_match.group(1) if abstract_match else ''

body_match = re.search(r'\\section\{Introduction\}(.*)\\end\{document\}', text, re.DOTALL)
body_text = body_match.group(1) if body_match else ''

print("=== DEFINITIONS IN ABSTRACT ===")
for m in re.finditer(r'([A-Za-z0-9\-]+(?:\s+[A-Za-z0-9\-]+){1,6})\s*\(([A-Z][A-Za-z0-9\-]+)\)', abstract_text):
    full_p, abb = m.group(1), m.group(2)
    count_in_abs = len(re.findall(r'\b' + re.escape(abb) + r'\b', abstract_text))
    print(f"  {abb} ('{full_p}'): {count_in_abs} occurrences in abstract")

print("\n=== DEFINITIONS IN BODY ===")
defs_in_body = []
for m in re.finditer(r'([A-Za-z0-9\-]+(?:\s+[A-Za-z0-9\-]+){1,6})\s*\(([A-Z][A-Za-z0-9\-]+)\)', body_text):
    full_p, abb = m.group(1), m.group(2)
    # ignore non-abbreviations like (Proposed), (Oracle)
    if abb in ['Proposed', 'Oracle']:
        continue
    defs_in_body.append((abb, full_p))
    count_in_body = len(re.findall(r'\b' + re.escape(abb) + r'\b', body_text))
    print(f"  {abb:<10} ('{full_p}'): {count_in_body} occurrences in body")

# Check for duplicates in defs_in_body
from collections import Counter
c = Counter([abb for abb, _ in defs_in_body])
print("\n=== DUPLICATE DEFINITIONS IN BODY ===")
duplicates = [k for k, v in c.items() if v > 1]
print("Duplicates:", duplicates if duplicates else "None!")

print("\n=== UNUSED ABBREVIATIONS IN BODY ===")
unused = [abb for abb, _ in defs_in_body if len(re.findall(r'\b' + re.escape(abb) + r'\b', body_text)) <= 1]
print("Unused:", unused if unused else "None!")

