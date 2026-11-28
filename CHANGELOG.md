# Changelog

All notable changes to this repository are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Hero banner, animated results preview, project catalog, gallery and Mermaid pipeline diagram in the README.
- `LICENSE` (MIT), `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `AGENTS.md` / `CLAUDE.md`.
- `.env.example` for the Azure AI notebooks.
- Zero-install environments: Dev Container (Codespaces), `Dockerfile` + `docker-compose.yml`.
- `requirements.txt`, `pyproject.toml` (ruff), `.pre-commit-config.yaml`, `.editorconfig`.
- `scripts/privacy_guard.py` and GitHub Actions CI (privacy guard, ruff, notebook validation), a weekly link check, Dependabot and release-notes categories.
- Issue templates (bug, question / suggestion) and a pull-request template.

### Known issues
- `03-plant-seedling-classification` and `04-face-detection-recognition` notebooks contain cells with stray indentation or two statements on one line (export artifacts). They are excluded from ruff until fixed.

## [1.0.0] - 2026-11-28

### Added
- 27 projects across `AI-ML-Projects/`, `Data-Science-Projects/` and `Robotics-Projects/`, each with a README, code and result figures.
- `TOPICS.md` per section.
