import subprocess
import os
import pypdf

with open("paper/FINAL.tex", "r", encoding="utf-8") as f:
    content = f.read()

# Let's inspect where figure* architecture and figure* profit_comparison are
print("architecture in content:", "architecture.png" in content)
print("profit_comparison in content:", "profit_comparison.png" in content)
