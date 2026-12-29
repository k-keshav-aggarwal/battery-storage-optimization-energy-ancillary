import re

with open('paper/FINAL.tex', encoding='utf-8') as f:
    text = f.read()

abstract_match = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', text, re.DOTALL)
abstract_text = abstract_match.group(1).strip() if abstract_match else ''

body_match = re.search(r'\\section\{Introduction\}(.*)\\end\{document\}', text, re.DOTALL)
body_text = body_match.group(1).strip() if body_match else ''

print("=== ABSTRACT TEXT ===")
print(abstract_text)

print("\n=== ACRONYMS IN ABSTRACT ===")
words_abs = re.findall(r'\b[A-Z][A-Z0-9\-]+[A-Z0-9]\b|\b[A-Z][a-z]+[A-Z][A-Za-z]*\b', abstract_text)
print("Upper-case tokens in abstract:", sorted(set(words_abs)))

# Find definitions in abstract:
defs_abs = re.findall(r'([A-Za-z0-9\-]+(?:\s+[A-Za-z0-9\-]+){1,6})\s*\(([A-Z][A-Za-z0-9\-]+)\)', abstract_text)
print("Explicit definitions in abstract:", defs_abs)

