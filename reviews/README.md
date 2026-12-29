# Reviews and Pre-Meeting Index

All reviews, guides, and current completion status for **"Anomaly-Aware Battery Energy Arbitrage Using Recurrent Autoencoders and Q-Learning"** ([`../paper/FINAL.tex`](../paper/FINAL.tex), [`../paper/FINAL.pdf`](../paper/FINAL.pdf)).

## Files in This Folder

| File | What it is |
|---|---|
| [`Review_2_Final_Manuscript.md`](Review_2_Final_Manuscript.md) | Latest verbatim review (priority revisions, grammar table, figures/tables feedback) |
| [`Paper_Review_and_Recommendations.docx`](Paper_Review_and_Recommendations.docx) | Earlier 13-point technical review (*Major technical revision*) |
| [`Revieewww.txt`](Revieewww.txt) | Earlier prose/style & 4-contribution rewrite review |
| [`Reviewer_desk.docx`](Reviewer_desk.docx) | General reviewer checklist (6-question rubric) |
| [`AbCon.txt`](AbCon.txt) | IEEE Transactions Abstract (7-step) and Conclusion (6-step) guide |
| [`Understanding a Research Article.pdf`](Understanding%20a%20Research%20Article.pdf) | Reference guide for reading research articles |

Related tracking files in `paper/`:
- [`../paper/revision_checklist.md`](../paper/revision_checklist.md) — Derived checklist for `Review_2_Final_Manuscript.md`
- [`../paper/author_response_and_rebuttal.md`](../paper/author_response_and_rebuttal.md) — Updated point-by-point response (synced to current `FINAL.tex` & `artifacts_v3`)

---

## Current Status (2026-12-28 — After Full Fixes & Rebuild)

- **Compiled PDF:** [`../paper/FINAL.pdf`](../paper/FINAL.pdf) — **9 balanced pages**, **0 overfull hboxes**, **0 undefined references/citations** (mirrored to `BSOEA/paper/`).
- **Latest review (`Review_2_Final_Manuscript.md`):** **Complete.** All 4 priority revisions, all 8 grammar edits, terminology rules, Fig. 1–7 improvements, and Table II/III/IV/VI fixes are in place.
- **Prose review (`Revieewww.txt`):** **Complete.** Natural IEEE American English, 4-contribution structure updated to `artifacts_v3` numbers, stiff phrasing cleaned up.
- **13-point technical review (`Paper_Review_and_Recommendations.docx`):** **All code/paper discrepancies fixed:**
  - Fixed SD vs. variance error in Section VI-B (`50.9%` lower SD, `75.9%` lower variance — not halved variance).
  - Clarified three-hub mean (`NP15`/`SP15`/`ZP26`) vs. standalone `SP15` in Section IV-B (`r = 0.980`, MAE `$3.22/MWh`).
  - Added positive- vs. negative-price proxy breakdown (`121` positive / `113` negative flags; `29/32` alerts at `0.5%` are negative, `3/32` positive; separate AUROC `0.959` positive / `0.999` negative).
  - Updated Section IV-C & IV-D with exact XGBoost hyperparameters/split and exact `src/attack.py` waveforms (20 events/seed, Naive plateau/reverting, Adaptive 6–10 h, Sinusoidal 7–11 h).
  - Added missing Naive (`±97.8%`) and Adaptive (`±226.0%`) SDs to Table IV and noted why near-zero damage inflates them.
  - Corrected break-even wording (marginal TP/FP evaluation vs. coupled SoC limits; 13 valid runs of 15) and updated the rebuttal to match `FINAL.tex` exactly.
- **Optional deeper items still worth confirming with your professor (new experiments/figures, not wording fixes):**
  1. Explicit DAM/RTM timeline clock diagram (Item 1).
  2. External CAISO operational alert validation (Flex Alert/EEA), PR-curve figure, and detection-delay metric (Item 8).
  3. Block bootstrap CIs on hourly series (Item 13).
