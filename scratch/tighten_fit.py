import re
import subprocess
import pypdf

with open('paper/FINAL.tex', 'r', encoding='utf-8') as f:
    text = f.read()

# 1. Compact Practical Limitations
old_lim = """Three operational limitations warrant mention:
(1) \\textbf{Degradation Modeling:} Linear throughput wear ($c_{\\text{deg}} = \\$2.50$/MWh)~\\cite{Xu_BESS_Degradation} accounts for cumulative cycling. However, it omits non-linear electro-thermal fatigue, depth-of-discharge effects, and temperature dynamics.
(2) \\textbf{Market Scope:} Validation focuses on CAISO nodal settlements. Settlement rules and reserve products differ across the Electric Reliability Council of Texas (ERCOT) and PJM Interconnection (PJM).
(3) \\textbf{Price-Taker Assumption:} The asset is modeled as a 10\\,MW / 10\\,MWh price-taker. Larger utility fleets require bi-level equilibrium bidding models to address price-maker feedback."""

new_lim = """Three operational limitations warrant mention: (1) \\textit{Degradation Modeling:} Linear throughput wear ($c_{\\text{deg}} = \\$2.50$/MWh)~\\cite{Xu_BESS_Degradation} accounts for cumulative cycling but omits non-linear electro-thermal fatigue, depth-of-discharge effects, and temperature dynamics. (2) \\textit{Market Scope:} Validation focuses on CAISO nodal settlements; settlement rules and reserve products differ across ERCOT and PJM. (3) \\textit{Price-Taker Assumption:} The 10\\,MW / 10\\,MWh asset is modeled as a price-taker; larger fleets require bi-level equilibrium bidding to address price-maker feedback."""

# 2. Compact Conclusion
old_conc = """Wholesale merchant storage faces an essential trade-off between monetizing rare scarcity spikes and mitigating cyber-telemetry corruption. This paper presented a causal dispatch architecture combining unsupervised recurrent autoencoders, tabular Q-learning, and asymmetric defensive filtering without price clairvoyance. Across 32,832 continuous settlement hours from CAISO, GRU-AE achieved 0.882 AUROC (0.985 for multi-hub spatial graphs). Anomaly conditioning quadrupled tabular Q-learning returns from \\$3,090 to \\$11,957. It reduced cross-seed policy variance by 99.0\\% and lowered physical battery throughput degradation by 37.3\\%. Under adversarial evaluation, defensive filtering recovered 71.6\\% of lost revenue under naive spoofing. However, it incurred negative recovery (down to $-58.3\\%$) against adaptive attacks due to severe false-alarm penalties. The derived break-even precision metric ($p^*$) proves that cyber-physical filters must be evaluated by net cash flow rather than classification accuracy alone. With 1.72\\,ms execution latency and a 44.6\\% revenue uplift from reserve co-optimization, this framework offers a practical blueprint for merchant storage operators. Future work will incorporate non-linear rainflow degradation models, multi-market validation across ERCOT and PJM, and strategic equilibrium bidding for price-maker storage fleets."""

new_conc = """Wholesale merchant storage faces an essential trade-off between monetizing rare scarcity spikes and mitigating cyber-telemetry corruption. This paper presented a causal dispatch architecture combining unsupervised recurrent autoencoders, tabular Q-learning, and asymmetric defensive filtering without price clairvoyance. Across 32,832 continuous settlement hours from CAISO, GRU-AE achieved 0.882 AUROC (0.985 for multi-hub spatial graphs). Anomaly conditioning quadrupled tabular Q-learning returns from \\$3,090 to \\$11,957, cut cross-seed policy variance by 99.0\\%, and reduced physical battery degradation by 37.3\\%. Under adversarial evaluation, defensive filtering recovered 71.6\\% of lost revenue under naive spoofing, but incurred negative recovery (down to $-58.3\\%$) against adaptive attacks due to severe false-alarm penalties ($-\\$64.28$ to $-\\$240.35$/event). The derived break-even precision metric ($p^*$) proves that cyber-physical filters must be evaluated by net cash flow rather than classification accuracy alone. Executing in 1.72\\,ms and securing a 44.6\\% revenue uplift from reserve co-optimization, this framework provides an operational blueprint for merchant storage. Future work will incorporate non-linear rainflow degradation models, multi-market validation across ERCOT and PJM, and strategic equilibrium bidding for price-maker storage fleets."""

assert old_lim in text, "old_lim not found"
assert old_conc in text, "old_conc not found"

text = text.replace(old_lim, new_lim, 1)
text = text.replace(old_conc, new_conc, 1)

with open('paper/FINAL.tex', 'w', encoding='utf-8') as f:
    f.write(text)

res = subprocess.run(['.\\tectonic.exe', 'paper\\FINAL.tex'], capture_output=True, text=True)
print('Tectonic exit:', res.returncode)
if res.returncode != 0:
    print(res.stderr[:500])

r = pypdf.PdfReader('paper/FINAL.pdf')
print('TOTAL PAGES:', len(r.pages))
for i, page in enumerate(r.pages, 1):
    txt = page.extract_text()
    print(f'Page {i}: {len(txt.splitlines())} lines')
