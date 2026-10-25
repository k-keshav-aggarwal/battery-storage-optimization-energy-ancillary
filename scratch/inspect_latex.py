import re

with open('paper/FINAL.tex', 'r', encoding='utf-8') as f:
    text = f.read()

lines = text.splitlines()

print("=== CHECKING ALL CAPTIONS ===")
for idx, line in enumerate(lines, 1):
    if r'\caption' in line:
        print(f"Line {idx}: {line}")

print("\n=== CHECKING ALL ENVIRONMENTS (BEGIN/END MATCHING) ===")
stack = []
for idx, line in enumerate(lines, 1):
    begins = re.findall(r'\\begin\{([^}]+)\}', line)
    ends = re.findall(r'\\end\{([^}]+)\}', line)
    for b in begins:
        stack.append((b, idx))
    for e in ends:
        if not stack:
            print(f"Unexpected \\end{{{e}}} at line {idx}")
        else:
            top_b, top_idx = stack.pop()
            if top_b != e:
                print(f"Mismatched environment at line {idx}: expected \\end{{{top_b}}} (started line {top_idx}), got \\end{{{e}}}")
if stack:
    for b, idx in stack:
        print(f"Unclosed \\begin{{{b}}} from line {idx}")

print("\n=== CHECKING MATH DELIMITERS $ ===")
# Count $ on each line (accounting for \$)
for idx, line in enumerate(lines, 1):
    # remove escaped \$
    s = line.replace(r'\$', '')
    # remove comments
    # find unescaped %
    c_pos = -1
    for c_i, ch in enumerate(s):
        if ch == '%' and (c_i == 0 or s[c_i-1] != '\\'):
            c_pos = c_i
            break
    if c_pos != -1:
        s = s[:c_pos]
    cnt = s.count('$')
    if cnt % 2 != 0:
        print(f"Line {idx} has odd number of $: {line.strip()[:100]}")

