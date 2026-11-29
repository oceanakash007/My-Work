# Changelog

All notable changes to this repository are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- **FDE-Projects/**: 60 FastAPI + Pydantic v2 microservices with synthetic-data generators (01 and 02 include Flutter / Kotlin / Swift mobile clients).
- **RAG-Projects/**: 13 RAG and LLM-engineering projects (RAG from scratch, enterprise RAG, GraphRAG, agentic / live / multimodal RAG, LangGraph agent, document intelligence, feature store, model gateway, labelling pipeline).
- **Hackathon-Projects/**: PayPal Dunning Agent (Next.js) and YouCam SkinVerdict (Node PWA, versions v0–v4).
- **Data-Science-Projects/applied-statistics/**: 89 reproducible statistics and econometrics studies sharing a `core/` library.
- **Data-Science-Projects/ml-pipelines/**: 4 end-to-end ML pipelines (PaySim fraud, Amazon recsys, Walmart M5, NYC taxi demand).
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
