# AGENTS.md

Instructions for AI coding agents (Claude Code, Codex, Cursor, Copilot, Gemini CLI, etc.) working in this repository. Humans are welcome to read it too.

## What this repo is

A portfolio of 195 self-contained projects. There is **no shared package or build step at the root**: each project folder stands alone (the only shared code is `Data-Science-Projects/applied-statistics/core/`, used by the 89 studies there).

```
AI-ML-Projects/<NN-project>/          Python notebooks (deep learning, recommenders, CV)
Data-Science-Projects/<area>/<NN-project>/   Python notebooks, .py, R scripts
Robotics-Projects/<NN-project>/       MATLAB .m scripts
FDE-Projects/<NN-project>/            FastAPI microservices (+ dataset_generator.py)
RAG-Projects/<NN-project>/            packaged Python RAG / LLM projects with their own pyproject, tests, CI config
Hackathon-Projects/<NN-project>/      Node / Next.js apps (never commit .env, .env.local, TLS keys)
```

Sub-projects may carry their own stricter `pyproject.toml` / `.pre-commit-config.yaml`. The repo-wide checks always use the root config (`ruff check --config pyproject.toml .`).

Each project folder contains `README.md`, the code, and optionally `images/` (result figures). Each section has a `README.md` (catalog) and `TOPICS.md` (one line per project).

## Hard rules: never break these

1. **No personal or institutional identifiers.** Never add a person's real name, student or staff ID, email address, phone number, university or college name, course or unit codes, or local machine paths (`C:\Users\...`, `/Users/...`, `/home/<name>`). The only allowed identity is the GitHub handle `oceanakash007` in repo URLs and the LICENSE.
2. **No secrets.** API keys, tokens and endpoints are read from environment variables (see `.env.example`). Never hard-code them, and never commit a `.env` file.
3. **No datasets or large binaries.** Do not commit `data/`, `*.csv`, `*.npy`, `*.h5`, `*.keras`, `*.pkl`, `*.joblib` or `*.mat`. Document the source in the project README instead.
4. **No third-party course material.** Do not add assignment briefs, question sheets, rubrics, starter templates or submitted reports. Describe the topic in your own words in `TOPICS.md` if needed.
5. **Keep notebook outputs.** Result outputs are part of the portfolio, so do not strip them. Do clear outputs that print secrets or local paths.

Run the guard before every commit. It is the same check CI runs:

```bash
python scripts/privacy_guard.py
```

## Conventions

- Data paths are relative: `data/<file>` next to the notebook.
- New project = new numbered folder `NN-kebab-case-name/` containing `README.md` with these sections: **Topic**, summary, **Techniques**, **Files**, **Data**, **How to run**, **Results**. Then add one line to the section `README.md` and `TOPICS.md`, and an entry in the root README catalog.
- Python style: `ruff` (config in `pyproject.toml`). Python 3.11.
- Figures go in the project's `images/` folder as PNG, named `figN_short_description.png`.
- Commit messages: imperative mood (`Add RRT step-size comparison`). Update `CHANGELOG.md` under `## [Unreleased]`.

## Useful commands

```bash
pip install -r requirements.txt          # core Python deps
python scripts/privacy_guard.py          # privacy / secret scan (must pass)
ruff check .                             # lint .py and .ipynb
pre-commit run --all-files               # all local hooks
docker compose up                        # Jupyter at http://localhost:8888
```
