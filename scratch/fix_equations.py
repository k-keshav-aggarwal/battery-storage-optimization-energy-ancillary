import re
import subprocess
import pypdf
import fitz

with open('paper/FINAL.tex', 'r', encoding='utf-8') as f:
    text = f.read()

# 1. Equation for stage rewards (line 171-174): split reward across two lines
old_reward_eq = r"""\begin{align}
r_t &= \left( p_t P_t^{\text{dis}} - p_t P_t^{\text{ch}} \right) \Delta t - \left[ c_{\text{fee}} \left( P_t^{\text{dis}} + P_t^{\text{ch}} \right) + c_{\text{deg}} \frac{P_t^{\text{dis}}}{\eta_{\text{dis}}} \right] \Delta t, \label{eq:reward} \\
Q(s,a) &\leftarrow Q(s,a) + \alpha \left[r_t + \gamma \max_{a'} Q(s',a') - Q(s,a)\right], \label{eq:qlearning}
\end{align}"""

new_reward_eq = r"""\begin{align}
r_t &= \left( p_t P_t^{\text{dis}} - p_t P_t^{\text{ch}} \right) \Delta t \nonumber \\
&\quad - \left[ c_{\text{fee}} \left( P_t^{\text{dis}} + P_t^{\text{ch}} \right) + c_{\text{deg}} \frac{P_t^{\text{dis}}}{\eta_{\text{dis}}} \right] \Delta t, \label{eq:reward} \\
Q(s,a) &\leftarrow Q(s,a) + \alpha \left[r_t + \gamma \max_{a'} Q(s',a') - Q(s,a)\right], \label{eq:qlearning}
\end{align}"""

assert old_reward_eq in text, "old_reward_eq not found"
text = text.replace(old_reward_eq, new_reward_eq)

# 2. Bellman contraction equation (lines 179-182): split into clean lines within column
old_bellman_eq = r"""\begin{align}
\|T Q_1 - T Q_2\|_\infty &= \max_{(s,a)} \gamma \Big| \sum_{s'} P(s' \mid s,a) \left( \max_{a'} Q_1 - \max_{a'} Q_2 \right) \Big| \nonumber \\
&\le \gamma \max_{s'} \left| \max_{a'} Q_1(s',a') - \max_{a'} Q_2(s',a') \right| \le \gamma \|Q_1 - Q_2\|_\infty,
\end{align}"""

new_bellman_eq = r"""\begin{align}
&\|T Q_1 - T Q_2\|_\infty \nonumber \\
&\quad = \max_{(s,a)} \gamma \Big| \sum_{s'} P(s' \mid s,a) \left( \max_{a'} Q_1 - \max_{a'} Q_2 \right) \Big| \nonumber \\
&\quad \le \gamma \max_{s'} \left| \max_{a'} Q_1(s',a') - \max_{a'} Q_2(s',a') \right| \nonumber \\
&\quad \le \gamma \|Q_1 - Q_2\|_\infty, \label{eq:contraction}
\end{align}"""

assert old_bellman_eq in text, "old_bellman_eq not found"
text = text.replace(old_bellman_eq, new_bellman_eq)

# 3. Damage and Recovery equation (lines 188-190): split side-by-side equations onto 2 lines
old_damage_eq = r"""\begin{equation}
\text{Dam.(\%)} = \frac{V_{\text{attack}} - V_{\text{clean}}}{V_{\text{clean}}} \times 100\%, \quad \text{Rec.(\%)} = \frac{V_{\text{defended}} - V_{\text{attack}}}{V_{\text{clean}} - V_{\text{attack}}} \times 100\%, \label{eq:damage}
\end{equation}"""

new_damage_eq = r"""\begin{align}
\text{Dam.(\%)} &= \frac{V_{\text{attack}} - V_{\text{clean}}}{V_{\text{clean}}} \times 100\%, \label{eq:damage} \\
\text{Rec.(\%)} &= \frac{V_{\text{defended}} - V_{\text{attack}}}{V_{\text{clean}} - V_{\text{attack}}} \times 100\%, \label{eq:recovery}
\end{align}"""

assert old_damage_eq in text, "old_damage_eq not found"
text = text.replace(old_damage_eq, new_damage_eq)

# 4. Also check headroom equation (Eq 4 / 6):
old_headroom_eq = r"""\begin{align}
&P_t^{\text{dis}} + C_t^{\text{ru}} + C_t^{\text{sp}} + C_t^{\text{nsp}} \le P_{\max}, \quad P_t^{\text{ch}} + C_t^{\text{rd}} \le P_{\max}, \label{eq:headroom} \\
&E_t \ge \frac{\tau_{\text{res}}}{\eta_{\text{dis}}} \left( C_t^{\text{ru}} + C_t^{\text{sp}} \right), \quad C - E_t \ge \eta_{\text{ch}} C_t^{\text{rd}} \tau_{\text{res}}, \label{eq:energy_res}
\end{align}"""

new_headroom_eq = r"""\begin{align}
P_t^{\text{dis}} + C_t^{\text{ru}} + C_t^{\text{sp}} + C_t^{\text{nsp}} &\le P_{\max}, \quad P_t^{\text{ch}} + C_t^{\text{rd}} \le P_{\max}, \label{eq:headroom} \\
E_t &\ge \frac{\tau_{\text{res}}}{\eta_{\text{dis}}} \left( C_t^{\text{ru}} + C_t^{\text{sp}} \right), \label{eq:energy_res} \\
C - E_t &\ge \eta_{\text{ch}} C_t^{\text{rd}} \tau_{\text{res}}, \nonumber
\end{align}"""

if old_headroom_eq in text:
    text = text.replace(old_headroom_eq, new_headroom_eq)
    print("Updated headroom equation")

# 5. Also check break-even equation:
old_be_eq = r"""\begin{equation}
p^*_i = \frac{|v_{\text{FP}, i}|}{|v_{\text{FP}, i}| + v_{\text{TP}, i}}, \quad \bar{p}^* = \frac{1}{K}\sum_{i=1}^K p^*_i,
\end{equation}"""

new_be_eq = r"""\begin{align}
p^*_i &= \frac{|v_{\text{FP}, i}|}{|v_{\text{FP}, i}| + v_{\text{TP}, i}}, \quad \bar{p}^* = \frac{1}{K}\sum_{i=1}^K p^*_i, \label{eq:breakeven}
\end{align}"""

if old_be_eq in text:
    text = text.replace(old_be_eq, new_be_eq)
    print("Updated break-even equation")

with open('paper/test_eq_fix.tex', 'w', encoding='utf-8') as f:
    f.write(text)

res = subprocess.run(['.\\tectonic.exe', 'paper/test_eq_fix.tex'], capture_output=True, text=True)
print("Exit code:", res.returncode)
for line in res.stderr.splitlines():
    if "Overfull" in line:
        print("  WARNING:", line)

r = pypdf.PdfReader('paper/test_eq_fix.pdf')
print("Total pages:", len(r.pages))
for i, p in enumerate(r.pages):
    print(f"  Page {i+1}: {len(p.extract_text())} chars")
