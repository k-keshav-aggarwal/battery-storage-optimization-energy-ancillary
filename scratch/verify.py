import pypdf
import re
import sys

sys.stdout.reconfigure(encoding='utf-8')

r = pypdf.PdfReader('paper/FINAL.pdf')
print(f'Total Pages: {len(r.pages)}')

# Check for ?? in all pages
has_qm = False
for i, page in enumerate(r.pages, 1):
    txt = page.extract_text()
    if '??' in txt:
        print(f'WARNING: ?? found on page {i}')
        has_qm = True
if not has_qm:
    print('PASS: Zero ?? across the entire PDF!')

# Check references on page 9
p9_txt = r.pages[8].extract_text()
missing_refs = []
for ref_num in range(1, 22):
    ref_tag = f'[{ref_num}]'
    if ref_tag not in p9_txt:
        missing_refs.append(ref_tag)

if not missing_refs:
    print('PASS: All references [1] to [21] are present on Page 9!')
else:
    print(f'WARNING: Missing references on Page 9: {missing_refs}')

# Check that no paragraph references two things together
with open('paper/FINAL.tex', 'r', encoding='utf-8') as f:
    text = f.read()

paras = text.split('\n\n')
print(f'Total LaTeX paragraphs: {len(paras)}')
issue_count = 0
for idx, p in enumerate(paras):
    p_clean = p.strip()
    if not p_clean: continue
    if p_clean.startswith('\\begin{table') or p_clean.startswith('\\begin{figure'):
        continue
    # find all fig/table refs
    fig_refs = re.findall(r'(?:Fig|Figure)[s]?\.?[~ ]*\\ref\{([^}]+)\}', p_clean)
    tab_refs = re.findall(r'Table[s]?[~ ]*\\ref\{([^}]+)\}', p_clean)
    multi_refs = re.findall(r'(?:Figs?|Tables?)\.[~ ]*\\ref\{[^}]+\}[–\-\s]*\\ref\{([^}]+)\}', p_clean)
    
    total = len(fig_refs) + len(tab_refs)
    if total > 1 or len(multi_refs) > 0 or 'Figs.' in p_clean or 'Tables.' in p_clean:
        print(f'ISSUE in Para {idx}: figs={fig_refs}, tabs={tab_refs}')
        print(p_clean[:150])
        issue_count += 1

if issue_count == 0:
    print('PASS: No paragraph references multiple figures/tables together! Every item has its own separate paragraph.')
