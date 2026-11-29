# Contributing

Thanks for taking the time to look around! This is a personal portfolio, so the most valuable contributions are **small and focused**:

| ✅ Welcome | 🚫 Please don't |
|---|---|
| Bug fixes (a cell that fails, a wrong formula, a broken link) | Large rewrites of a project's approach |
| Reproducibility fixes (pinned versions, relative paths) | Adding datasets or model weights to the repo |
| Clearer docs, typo fixes, better figure labels | Adding assignment briefs, solutions to someone's coursework, or other third-party course material |
| Suggestions via Issues ("have you tried…?") | Commits that contain names, emails, IDs or API keys |

## How to contribute

1. **Open an issue first** for anything bigger than a typo, using the [issue templates](https://github.com/oceanakash007/My-Work/issues/new/choose).
2. Fork the repo and create a branch: `git checkout -b fix/rrt-collision-check`.
3. Set up the environment, using one of:
   - `pip install -r requirements.txt`
   - `docker compose up`
   - the **Open in Codespaces** button in the README
4. Install the hooks once: `pip install pre-commit && pre-commit install`.
5. Make your change. Keep notebook outputs if they are results, and re-run the notebook if you changed its code.
6. Run the checks:
   ```bash
   python scripts/privacy_guard.py
   ruff check .
   ```
7. Add a line to [`CHANGELOG.md`](CHANGELOG.md) under `## [Unreleased]`.
8. Open a pull request and fill in the checklist in the template.

## Adding or changing a project

Follow the folder and README conventions in [AGENTS.md](AGENTS.md#conventions). Every project README has the same sections (Topic, Techniques, Files, Data, How to run, Results), so readers can jump between projects easily.

## Code of conduct

By participating you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
