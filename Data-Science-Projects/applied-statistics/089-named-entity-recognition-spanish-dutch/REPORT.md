# Report — 089 NER for Spanish and Dutch

**Question.** How far do hand-crafted features go on two languages?

**Answer.** About 80 F1 in both languages (Spanish 79.7, Dutch 78.7), comparable to the best CoNLL-2002 shared-task systems, with a short language-independent feature set and no tuning.

- **Which features matter.** Orthography (shape and affixes) does most of the work. The context window adds about 4 points, and POS less than 1.
- **What limits performance.** Memorisation: recall is about 90% for names seen in training and about 65% for unseen names. Dutch has more unseen names.
- **Caveats.**
  - Regularisation was fixed rather than tuned.
  - The POS tags are gold-standard, so the POS gain is an upper bound.

Full numbers are in `reports/results.md`. The manuscript is `paper/main.pdf`.
