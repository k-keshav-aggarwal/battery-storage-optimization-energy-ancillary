with open('paper/FINAL.tex', 'r', encoding='utf-8') as f:
    text = f.read()

# 1. Polish contribution item 4 header
old_c4 = r"\item \textbf{Sub-Hourly Scalability and Ancillary Co-Optimization:}"
new_c4 = r"\item \textbf{Sub-Hourly Ancillary Co-Optimization and Scalability:}"
assert old_c4 in text, "old_c4 not found"
text = text.replace(old_c4, new_c4)

# 2. Polish operational limitations to continuous flowing paragraph
old_lim = r"""Three operational limitations warrant mention:
(1)~\textit{Degradation Physics:} Linear throughput wear ($c_{\text{deg}} = \$2.50/\text{MWh}$)~\cite{Xu_BESS_Degradation} accounts for cumulative cycling wear but omits non-linear electro-thermal fatigue, depth-of-discharge non-linearities, and ambient temperature dynamics.
(2)~\textit{Market Scope:} Empirical validation focuses on CAISO nodal settlements; settlement rules and reserve definitions differ in other regions such as PJM and ERCOT.
(3)~\textit{Price-Taker Formulation:} The asset is modeled as a 10\,MW / 10\,MWh price-taker. Larger utility fleets operating hundreds of megawatts require bi-level equilibrium bidding models to address price-maker feedback."""

new_lim = r"""Three operational limitations warrant mention: (1)~\textit{Degradation Physics:} Linear throughput wear ($c_{\text{deg}} = \$2.50/\text{MWh}$)~\cite{Xu_BESS_Degradation} accounts for cumulative cycling wear but omits non-linear electro-thermal fatigue, depth-of-discharge non-linearities, and ambient temperature dynamics; (2)~\textit{Market Scope:} Empirical validation focuses on CAISO nodal settlements; settlement rules and reserve definitions differ in other regions such as PJM and ERCOT; and (3)~\textit{Price-Taker Formulation:} The asset is modeled as a 10\,MW / 10\,MWh price-taker, whereas larger utility fleets operating hundreds of megawatts require bi-level equilibrium bidding models to address price-maker feedback."""

assert old_lim in text, "old_lim not found"
text = text.replace(old_lim, new_lim)

with open('paper/FINAL.tex', 'w', encoding='utf-8') as f:
    f.write(text)

print("Applied polish successfully")
