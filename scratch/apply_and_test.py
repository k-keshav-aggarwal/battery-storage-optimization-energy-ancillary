import re

with open('paper/FINAL.tex', encoding='utf-8') as f:
    content = f.read()

from test_replacements import replacements

replacements_updated = []
for target, replacement in replacements:
    if "low-latency gated recurrent units (GRUs)" in replacement:
        replacement = replacement.replace("low-latency gated recurrent units (GRUs)", "low-latency gated recurrent units")
    replacements_updated.append((target, replacement))

for target, replacement in replacements_updated:
    content = content.replace(target, replacement)

with open('scratch/FINAL_test.tex', 'w', encoding='utf-8') as f:
    f.write(content)

print("scratch/FINAL_test.tex updated.")
