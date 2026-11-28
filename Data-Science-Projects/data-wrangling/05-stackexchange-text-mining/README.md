# Text Mining the Data Science StackExchange

**Topic:** Mine a Q&A community dump for topics, sentiment, geography and what makes a high-quality post.

Converts the StackExchange XML dump to CSV with a custom two-pass parser. Covers regex feature extraction (URLs, code blocks, emails), a word cloud, tag frequencies, posting activity over time, TF-IDF + LDA topic modelling with coherence, sentiment analysis, a geographic choropleth, hypothesis tests and a post-quality classifier.

## Techniques

- XML parsing
- Regular expressions
- TF-IDF, LDA, coherence
- Sentiment analysis
- Plotly choropleth
- Hypothesis testing
- Logistic regression

## Files

- `stackexchange_text_mining.ipynb`

## Data

**Data Science StackExchange data dump** (Internet Archive, `datascience.stackexchange.com.7z`; CC BY-SA).

Datasets are **not** stored in this repository. Download them from the source above.

## How to run

Place the dataset files in a `data/` folder next to the notebook, then run all cells in Jupyter.
