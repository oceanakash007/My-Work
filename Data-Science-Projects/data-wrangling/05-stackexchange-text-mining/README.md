# Text Mining the Data Science StackExchange

**Topic:** Mine a Q&A community dump for topics, sentiment, geography and what makes a high-quality post.

Converts the StackExchange XML dump to CSV with a custom two-pass parser. Covers regex feature extraction (URLs, code blocks, emails), a word cloud, tag frequencies, posting activity over time, TF-IDF + LDA topic modelling with coherence, sentiment analysis, a geographic choropleth, hypothesis tests and a post-quality classifier.

## Pipeline

```mermaid
flowchart LR
  A["Public data"]
  B["XML parsing"]
  C["Regular expressions"]
  D["TF-IDF, LDA, coherence"]
  E["Evaluate"]
  F["Results"]
  A --> B
  B --> C
  C --> D
  D --> E
  E --> F
```

## Results

<table>
  <tr>
    <td align="center" width="50%"><img src="images/notebook-output-1.png" alt="Notebook output 1" width="100%"/><br/><sub>Notebook output 1</sub></td>
    <td align="center" width="50%"><img src="images/notebook-output-2.png" alt="Notebook output 2" width="100%"/><br/><sub>Notebook output 2</sub></td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="images/notebook-output-3.png" alt="Notebook output 3" width="100%"/><br/><sub>Notebook output 3</sub></td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="images/notebook-output-4.png" alt="Notebook output 4" width="100%"/><br/><sub>Notebook output 4</sub></td>
  </tr>
</table>

<sub>Figures saved from the executed notebook.</sub>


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
