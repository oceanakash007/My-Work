# Report — 084 Gutenberg authorship attribution

**Question.** How short can a passage be and still be attributed reliably?

**Answer.** In a closed set of 12 stylistically distinct Gutenberg authors, about 1,000 words is enough: accuracy is 96–97% with whole books held out. Accuracy is about 90% at 500 words, 72–77% at 250 words, and poor below that.

- **Method choice matters only for short texts.** At 50 words cosine Delta scores 54%, while Burrows's Delta is at chance (11%), because zero counts dominate the mean absolute z-difference.
- **The benchmark is easy, so these are upper bounds.** The authors differ in genre and period, and Shakespeare's perfect accuracy reflects drama versus prose. Real disputes involve fewer, more similar candidates and are harder.
- **Leakage was checked.** Alternating within-book blocks gave 97% against 96% for leave-one-book-out, so book-specific vocabulary did not inflate results here. Holding out whole books is still the right design.
- **Limitations.** Only three authors could be held out, and the intervals rest on nine books.

Full numbers are in `reports/results.md`. The manuscript is `paper/main.pdf`.
