import pypdf

reader = pypdf.PdfReader('paper/FINAL.pdf')
print(f"Total pages: {len(reader.pages)}")
for i, p in enumerate(reader.pages):
    txt = p.extract_text()
    figs = [f for f in ['Fig. 1', 'Fig. 2', 'Fig. 3', 'Fig. 4', 'Fig. 5', 'Fig. 6', 'Fig. 7'] if f in txt]
    tabs = [t for t in ['TABLE I', 'TABLE II', 'TABLE III', 'TABLE IV', 'TABLE V', 'TABLE VI'] if t in txt]
    lines = [l.strip() for l in txt.split('\n') if l.strip()]
    top = lines[0].encode('ascii', 'ignore').decode() if lines else ''
    bot = lines[-1].encode('ascii', 'ignore').decode() if lines else ''
    print(f"Page {i+1} ({len(txt)} chars): top='{top[:40]}' bot='{bot[:40]}' | Figs={figs}, Tabs={tabs}")
