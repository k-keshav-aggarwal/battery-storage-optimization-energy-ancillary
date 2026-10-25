import re
import subprocess
import pypdf

with open('paper/FINAL.tex', 'r', encoding='utf-8') as f:
    text = f.read()

# 1. Concise VI-A
old_6a = """Comparative evaluation across detector architectures reveals a fundamental rift between reconstruction error and anomaly detection. Although the VAE achieved the lowest reconstruction error (\\$7.85/MWh), its detection capability was near random (AUROC 0.534). Continuous Gaussian latent priors act as low-pass filters. During scarcity events, latent regularization pulls reconstructions toward intraday means (+42.8\\% bias). This dampens reconstruction residuals below detection thresholds. Diffusion models encounter similar difficulties across multi-hub channels (AUROC 0.528). Auxiliary price streams add orthogonal noise without directional reverse-diffusion guidance. In contrast, recurrent autoencoders (GRU-AE: 0.882 AUROC; LSTM-AE: 0.859 AUROC) track diurnal cycles through hidden states. Their bottlenecks cannot compress abrupt price excursions. Sudden spikes produce sharp residual errors. Multi-hub GNN-AE achieves 0.985 AUROC. However, a paired bootstrap test against MV-LSTM yields a 95\\% confidence interval of $[-0.102, +0.281]$ (including zero). This confirms that regional telemetry drives detection gains rather than graph attention complexity alone. Bypassing the Stage 1 iForest yields comparable AUROC ($0.869 \\pm 0.041$ vs.\\ 0.882). However, inference latency surges $3.2\\times$ ($1.14\\,\\text{ms} \\to 3.65\\,\\text{ms}$). The pre-filter thus serves as an efficient screening gate."""

new_6a = """Comparative evaluation reveals a fundamental rift between reconstruction error and anomaly detection. Although the VAE achieved the lowest reconstruction error (\\$7.85/MWh), its detection capability was near random (AUROC 0.534). Continuous Gaussian latent priors act as low-pass filters; during scarcity events, latent regularization pulls reconstructions toward intraday means (+42.8\\% bias), dampening residuals below detection thresholds. Diffusion models encounter similar difficulties across multi-hub channels (AUROC 0.528), as auxiliary streams introduce orthogonal noise without directional reverse guidance. In contrast, recurrent autoencoders (GRU-AE: 0.882 AUROC; LSTM-AE: 0.859 AUROC) track diurnal cycles through hidden memory; their bottlenecks cannot compress abrupt price excursions, generating sharp residual errors. Multi-hub GNN-AE attains 0.985 AUROC, though a paired bootstrap test against MV-LSTM yields a 95\\% confidence interval of $[-0.102, +0.281]$ (including zero), confirming regional telemetry drives gains over graph attention complexity. Bypassing Stage 1 iForest yields comparable AUROC ($0.869 \\pm 0.041$ vs.\\ 0.882) but surges inference latency $3.2\\times$ ($1.14\\,\\text{ms} \\to 3.65\\,\\text{ms}$), proving its utility as a screening gate."""

# 2. Concise VI-B
old_6b = """DQN agents underperformed tabular controllers (\\$5,246--\\$5,931 vs.\\ \\$12,240) and heuristic baselines (\\$13,089). Heavy-tailed scarcity rewards induce gradient instability and value overestimation in neural approximators. Conversely, tabular Q-learning on discrete tuples $s=(p_z, a_{\\text{flag}}, s_{\\text{soc}})$ ($|\\mathcal{S}|=250$) converges strictly via Banach fixed-point contraction ($\\gamma = 0.95 < 1$). Conditioning states on recurrent alerts quadruples test profits from \\$3,090 to \\$11,957. It simultaneously reduces cross-seed standard deviation by 89.9\\% (a 99.0\\% variance reduction). Furthermore, anomaly states suppress exploratory cycling during narrow spreads ($\\le \\$15$/MWh). This cuts annual degradation by 37.3\\% (from 1,420 to 890 cycles)."""

new_6b = """DQN agents underperformed tabular controllers (\\$5,246--\\$5,931 vs.\\ \\$12,240) and heuristics (\\$13,089) due to gradient instability and value overestimation under heavy-tailed scarcity rewards. Conversely, tabular Q-learning on discrete tuples $s=(p_z, a_{\\text{flag}}, s_{\\text{soc}})$ ($|\\mathcal{S}|=250$) converges strictly via Banach contraction ($\\gamma = 0.95 < 1$). Recurrent alert conditioning quadruples test profits from \\$3,090 to \\$11,957 and slashes cross-seed policy variance by 99.0\\% (89.9\\% standard deviation reduction), while suppressing exploratory cycling during narrow spreads ($\\le \\$15$/MWh) to cut annual degradation wear by 37.3\\% (from 1,420 to 890 cycles)."""

assert old_6a in text, "old_6a not found"
assert old_6b in text, "old_6b not found"

text = text.replace(old_6a, new_6a, 1)
text = text.replace(old_6b, new_6b, 1)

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
