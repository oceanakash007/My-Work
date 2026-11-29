# Report — 088 Tweet device attribution

**Question.** Can the posting device be predicted from text and time of day?

**Answer.** Yes. Trained on the first year of the campaign, the model reaches AUC 0.95 on the following nine months. Metadata alone (links, hashtags, morning posting) reaches 0.94, and text with links removed 0.90. Random CV did not overstate performance.

- **The caveat that matters.** Device is a proxy label. After the account went iPhone-only in March 2017, 59% of tweets looked "Android-like" (against 10% of iPhone tweets before), so the device label stopped tracking the writing style. Temporal validation that ends before the switch cannot detect this.
- **Limitations.**
  - There is no ground truth for authorship.
  - Deleted tweets may be missing.
  - Only one model family was used.

Full numbers are in `reports/results.md`. The manuscript is `paper/main.pdf`.
