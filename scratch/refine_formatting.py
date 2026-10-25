import re
import subprocess

with open('paper/FINAL.tex', 'r', encoding='utf-8') as f:
    text = f.read()

# 1. Break long eq:reward across lines
old_reward = r"""\begin{align}
r_t &= \left( p_t P_t^{\text{dis}} - p_t P_t^{\text{ch}} \right) \Delta t - \left[ c_{\text{fee}} \left( P_t^{\text{dis}} + P_t^{\text{ch}} \right) + c_{\text{deg}} \frac{P_t^{\text{dis}}}{\eta_{\text{dis}}} \right] \Delta t, \label{eq:reward} \\
Q(s,a) &\leftarrow Q(s,a) + \alpha \left[r_t + \gamma \max_{a'} Q(s',a') - Q(s,a)\right], \label{eq:qlearning}
\end{align}"""

new_reward = r"""\begin{align}
r_t &= \left( p_t P_t^{\text{dis}} - p_t P_t^{\text{ch}} \right) \Delta t \nonumber \\
&\quad - \left[ c_{\text{fee}} \left( P_t^{\text{dis}} + P_t^{\text{ch}} \right) + c_{\text{deg}} \frac{P_t^{\text{dis}}}{\eta_{\text{dis}}} \right] \Delta t, \label{eq:reward} \\
Q(s,a) &\leftarrow Q(s,a) + \alpha \left[r_t + \gamma \max_{a'} Q(s',a') - Q(s,a)\right], \label{eq:qlearning}
\end{align}"""

assert old_reward in text, "old_reward not found"
text = text.replace(old_reward, new_reward)

# 2. Break long eq:contraction
old_contract = r"""\begin{align}
\|\mathcal{T} Q_1 - \mathcal{T} Q_2\|_\infty &= \max_{(s,a)} \gamma \Big| \sum_{s'} P(s' \mid s,a) \left( \max_{a'} Q_1 - \max_{a'} Q_2 \right) \Big| \nonumber \\
&\le \gamma \max_{s'} \left| \max_{a'} Q_1(s',a') - \max_{a'} Q_2(s',a') \right| \nonumber \\
&\le \gamma \|Q_1 - Q_2\|_\infty, \label{eq:contraction}
\end{align}"""

new_contract = r"""\begin{align}
&\|\mathcal{T} Q_1 - \mathcal{T} Q_2\|_\infty \nonumber \\
&\quad = \max_{(s,a)} \gamma \Big| \sum_{s'} P(s' \mid s,a) \left( \max_{a'} Q_1 - \max_{a'} Q_2 \right) \Big| \nonumber \\
&\quad \le \gamma \max_{s'} \left| \max_{a'} Q_1(s',a') - \max_{a'} Q_2(s',a') \right| \nonumber \\
&\quad \le \gamma \|Q_1 - Q_2\|_\infty, \label{eq:contraction}
\end{align}"""

assert old_contract in text, "old_contract not found"
text = text.replace(old_contract, new_contract)

# 3. Break long eq:damage
old_dam = r"""\begin{equation}
\text{Dam.(\%)} = \frac{V_{\text{attack}} - V_{\text{clean}}}{V_{\text{clean}}} \times 100\%, \quad \text{Rec.(\%)} = \frac{V_{\text{defended}} - V_{\text{attack}}}{V_{\text{clean}} - V_{\text{attack}}} \times 100\%, \label{eq:damage}
\end{equation}"""

new_dam = r"""\begin{align}
\text{Dam.(\%)} &= \frac{V_{\text{attack}} - V_{\text{clean}}}{V_{\text{clean}}} \times 100\%, \label{eq:damage} \\
\text{Rec.(\%)} &= \frac{V_{\text{defended}} - V_{\text{attack}}}{V_{\text{clean}} - V_{\text{attack}}} \times 100\%, \label{eq:recovery}
\end{align}"""

assert old_dam in text, "old_dam not found"
text = text.replace(old_dam, new_dam)

# 4. Table I formatting
old_tab1 = r"""\begin{tabularx}{\columnwidth}{lcccX}"""
new_tab1 = r"""\begin{tabularx}{\columnwidth}{lccc>{\raggedright\arraybackslash}X}"""
assert old_tab1 in text, "old_tab1 not found"
text = text.replace(old_tab1, new_tab1)

# 5. Table VI formatting
old_tab6 = r"""\begin{tabularx}{\columnwidth}{llcccc}"""
new_tab6 = r"""\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llcccc}"""
old_tab6_end = r"""\bottomrule
\end{tabularx}"""
new_tab6_end = r"""\bottomrule
\end{tabular*}"""
assert old_tab6 in text, "old_tab6 not found"
assert old_tab6_end in text, "old_tab6_end not found"
text = text.replace(old_tab6, new_tab6)
text = text.replace(old_tab6_end, new_tab6_end)

with open('paper/FINAL.tex', 'w', encoding='utf-8') as f:
    f.write(text)

print("Applied math and table width refinements.")
