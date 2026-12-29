import re

with open('paper/FINAL.tex', encoding='utf-8') as f:
    text = f.read()

abstract_match = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', text, re.DOTALL)
abstract_text = abstract_match.group(1) if abstract_match else ''

body_match = re.search(r'\\section\{Introduction\}(.*)\\end\{document\}', text, re.DOTALL)
body_text = body_match.group(1) if body_match else ''

# Look for definitions like "Term Name (ABBR)"
# e.g., "gated recurrent unit autoencoder (GRU-AE)"
matches = re.findall(r'(([A-Za-z\-]+(?:\s+[A-Za-z\-]+){0,6})\s*\(([A-Z][A-Za-z0-9\-]+)\))', text)

print("Found parenthetical patterns:")
for full_match, phrase, abbr in matches:
    # check occurrences in abstract and body
    in_abs = abbr in abstract_text
    count_body = len(re.findall(r'\b' + re.escape(abbr) + r'\b', body_text))
    print(f"Abbr: {abbr:<12} | Phrase: '{phrase}' | In Abs: {in_abs} | Count in Body: {count_body}")

