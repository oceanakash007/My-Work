# Report — 086 Tweet sentiment

**Question.** How much of tweet sentiment classification relies on emoticons?

**Answer.** Almost all of it. In this corpus the labels coincide with emoticons (99%), and a rule based on emoticons alone makes no errors. Near-perfect accuracy (99.8%) collapses to 78% once emoticons are removed.

- **What is learned after removal does not transfer.** On movie-review sentences, tweet-trained models score 57–58%. An untrained lexicon gets 64% and an in-domain model 79%.
- **Recommendation.** Strip the labelling signal before training or evaluating on distant-supervision data, and check models on an independently labelled set.
- **Caveats.**
  - Only Western ASCII emoticons are covered, and a few spaced ": )" forms remain undetected.
  - The transfer test confounds domain shift with label definition.

Full numbers are in `reports/results.md`. The manuscript is `paper/main.pdf`.
