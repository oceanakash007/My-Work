"""Environment-layered configuration.

Three layers, applied in order: ``configs/base.yaml``, then
``configs/<env>.yaml``, then environment variables (``RAG_`` prefix, ``__``
for nesting). Anything that changes between environments belongs in YAML;
anything that must never appear in a repository belongs in the environment.

The one rule enforced in code rather than by convention: production refuses to
start with a development secret or a weak one. A warning nobody reads is not a
control.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


def _find_repo_root() -> Path:
    """Locate the directory holding ``configs/`` and ``data/``.

    Naively this is ``Path(__file__).parents[2]``, which is correct for an
    editable install (``src/kgrag/settings.py`` -> repo root) and **wrong for
    every other kind**. After a plain ``pip install .`` the module lives in
    ``site-packages/kgrag/``, so two levels up is ``lib/python3.11`` and every
    relative path resolves under the virtualenv. The symptom is
    ``FileNotFoundError: corpus directory not found:
    .../lib/python3.11/data/corpus``.

    That matters more than it sounds: the Dockerfile does a non-editable
    install, so the image would have failed at first run. A development
    workflow that only ever uses ``pip install -e`` hides this completely --
    which is why the release checklist includes a clean non-editable install.

    So: walk up looking for the marker, and fall back to the working
    directory, which is where a deployed process's data lives (the image sets
    ``WORKDIR /app`` and copies ``configs/`` and ``data/`` there).
    ``RAG_REPO_ROOT`` overrides both, for deployments that keep data elsewhere.
    """
    override = os.environ.get("RAG_REPO_ROOT")
    if override:
        return Path(override).resolve()
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "configs" / "base.yaml").is_file():
            return candidate
    return Path.cwd()


REPO_ROOT = _find_repo_root()
CONFIG_DIR = REPO_ROOT / "configs"

# RFC 7518 section 3.2: an HS256 key must be at least the hash output size.
# Anything shorter is recovered offline from a single captured token.
MIN_SECRET_BYTES = 32


class ChunkSettings(BaseModel):
    model_config = {"extra": "forbid"}

    target_chars: int = Field(default=1200, ge=200)
    overlap_chars: int = Field(default=150, ge=0)
    # Extraction quality is sensitive to chunk size in a way that vector RAG is
    # not: a relation whose subject and object fall either side of a chunk
    # boundary is simply lost, and no amount of retrieval tuning recovers it.
    # Overlap is therefore about relation recall here, not about answer
    # continuity, and 150 characters is roughly one sentence of this corpus.
    min_chars: int = Field(default=200, ge=50)


class ExtractionSettings(BaseModel):
    model_config = {"extra": "forbid"}

    extractor: Literal["pattern", "llm", "auto"] = "auto"
    # "auto" means: use the LLM extractor if a provider is configured, else the
    # deterministic pattern extractor. Quickstart must work with no API key,
    # and silently producing an empty graph would be the worst possible
    # default.
    max_triples_per_chunk: int = Field(default=40, ge=1)
    min_confidence: float = Field(default=0.30, ge=0.0, le=1.0)
    gleaning_rounds: int = Field(default=1, ge=1, le=3)
    # "Gleaning" is the second extraction pass over the same chunk asking only
    # for what was missed. It measurably raises recall on dense text; each
    # round costs a full LLM call per chunk, which is why it is 1 by default.


class ResolutionSettings(BaseModel):
    model_config = {"extra": "forbid"}

    # Candidate generation. Deliberately generous: a pair that never becomes a
    # candidate can never be merged, so blocking recall is a hard ceiling on
    # resolution recall.
    block_ngram_size: int = Field(default=3, ge=2, le=5)
    block_jaccard_min: float = Field(default=0.25, ge=0.0, le=1.0)
    max_candidates_per_entity: int = Field(default=25, ge=1)

    # Decision thresholds.
    fuzzy_accept: float = Field(default=94.0, ge=0.0, le=100.0)
    fuzzy_reject: float = Field(default=62.0, ge=0.0, le=100.0)
    embedding_accept: float = Field(default=0.88, ge=0.0, le=1.0)
    require_same_type: bool = True
    use_llm_judge: bool = True
    # The band between fuzzy_reject and fuzzy_accept is where the embedding
    # check and the LLM judge earn their cost. Outside the band the string
    # evidence is decisive and calling a model is waste.

    allow_acronyms: bool = True
    max_length_ratio: float = Field(default=3.0, ge=1.0)
    # "ACA" vs "Atlantic Commerce Authority" is a 6x length ratio and is a real
    # merge, but it is only reached through the acronym rule; the ratio guard
    # applies to the string-similarity path, where a large ratio means the
    # shorter string is a substring of a longer, different name.


class GraphSettings(BaseModel):
    model_config = {"extra": "forbid"}

    backend: Literal["memory", "neo4j"] = "memory"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_database: str = "neo4j"
    store_path: str = "var/graph"
    min_relation_support: int = Field(default=1, ge=1)
    # Raising this to 2 drops single-mention relations. It sharply improves
    # precision and sharply reduces recall on small corpora, where most true
    # relations are stated once. Left at 1 for this corpus; OPERATIONS.md
    # explains when to raise it.


class CommunitySettings(BaseModel):
    model_config = {"extra": "forbid"}

    algorithm: Literal["leiden", "leiden_igraph"] = "leiden"
    resolution: float = Field(default=1.0, gt=0.0)
    levels: int = Field(default=3, ge=1, le=6)
    seed: int = 20260913
    min_community_size: int = Field(default=2, ge=1)
    max_iterations: int = Field(default=12, ge=1)
    randomness: float = Field(default=0.01, ge=0.0)
    # Leiden's refinement phase merges nodes into a random well-connected
    # neighbouring community rather than the best one, with `randomness`
    # controlling the spread. Zero makes refinement greedy and loses the
    # ability to escape a local optimum; large values make the partition
    # unstable between runs. 0.01 follows Traag et al. (2019).

    summary_max_entities: int = Field(default=24, ge=3)
    summary_max_relations: int = Field(default=32, ge=3)
    summarise_levels: list[int] = Field(default_factory=lambda: [0, 1, 2])


class RetrievalSettings(BaseModel):
    model_config = {"extra": "forbid"}

    hops: int = Field(default=2, ge=1, le=4)
    max_seed_entities: int = Field(default=6, ge=1)
    max_subgraph_entities: int = Field(default=60, ge=5)
    max_context_units: int = Field(default=40, ge=5)
    entity_link_min_score: float = Field(default=0.40, ge=0.0, le=1.0)
    local_confidence_min: float = Field(default=0.35, ge=0.0, le=1.0)
    # Below this the local path declares itself unreliable and the router falls
    # back to vector search. The failure this prevents is the worst one a graph
    # system has: a confident answer assembled from a subgraph that is about a
    # different entity than the one the user named.

    global_top_communities: int = Field(default=8, ge=1)
    global_level: int = Field(default=1, ge=0)
    global_relative_cutoff: float = Field(default=0.30, ge=0.0, le=1.0)
    # A community is kept if its similarity to the query is at least this
    # FRACTION of the best-matching community's similarity -- not an absolute
    # cosine. The distinction is not a nicety: a global question is a handful
    # of terms and a community summary is several hundred, so their cosine is
    # small by construction (0.02-0.10 on this corpus) no matter how relevant
    # the community is. An absolute threshold anywhere near a "sensible"
    # value therefore rejects every community for every global query, and the
    # mode silently never fires -- which is exactly what happened here before
    # the cutoff was made relative.
    global_absolute_floor: float = Field(default=0.005, ge=0.0, le=1.0)
    # A tiny absolute floor still earns its place: it distinguishes "these
    # communities are the best match" from "nothing in the corpus is about
    # this at all", which the relative cutoff alone cannot see.
    include_source_chunks: bool = True
    chunks_per_entity: int = Field(default=2, ge=0)
    vector_top_k: int = Field(default=8, ge=1)


class LLMSettings(BaseModel):
    model_config = {"extra": "forbid"}

    provider: Literal["extractive", "openai", "anthropic"] = "extractive"
    model: str = "gpt-4o-mini"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=900, ge=64)
    timeout_seconds: float = Field(default=45.0, gt=0)
    max_context_chars: int = Field(default=14000, ge=1000)


class AuthSettings(BaseModel):
    model_config = {"extra": "forbid"}

    require_auth: bool = False
    jwt_algorithms: list[str] = Field(default_factory=lambda: ["HS256"])
    jwt_issuer: str = ""
    jwt_audience: str = "kgrag"
    rate_limit_per_minute: int = Field(default=60, ge=1)


class EvalSettings(BaseModel):
    model_config = {"extra": "forbid"}

    golden_path: str = "src/kgrag/eval/golden/golden_set.yaml"
    merge_labels_path: str = "data/labels/merge_decisions.yaml"
    community_truth_path: str = "data/labels/community_truth.yaml"
    baseline_path: str = "eval_baseline.json"

    # Thresholds are set from measured behaviour with a margin, not from
    # round numbers. The current offline configuration scores faithfulness
    # 1.000, recall 0.974, relevancy 0.638, precision 0.419, mode 1.000.
    min_faithfulness: float = Field(default=0.80, ge=0.0, le=1.0)
    min_context_recall: float = Field(default=0.85, ge=0.0, le=1.0)
    min_answer_relevancy: float = Field(default=0.55, ge=0.0, le=1.0)
    min_mode_accuracy: float = Field(default=0.90, ge=0.0, le=1.0)
    min_resolution_f1: float = Field(default=0.85, ge=0.0, le=1.0)

    # Context precision is LOWER than the vector baseline (0.42 vs 0.59) and
    # the threshold reflects that rather than hiding it. A two-hop subgraph
    # deliberately retrieves the target entity's neighbourhood, and document-
    # level precision counts every neighbour as a miss -- so precision is the
    # price paid for the joins, not a defect to tune away.
    #
    # This threshold must not be raised without checking the multi-hop
    # examples. Setting hops=1 lifts precision to 0.64 and makes M04
    # unanswerable, which is the metric rewarding the removal of the only
    # capability the graph has that a retriever does not.
    min_context_precision: float = Field(default=0.35, ge=0.0, le=1.0)
    regression_tolerance: float = Field(default=0.02, ge=0.0, le=0.5)


class ObservabilitySettings(BaseModel):
    model_config = {"extra": "forbid"}

    log_level: str = "INFO"
    log_json: bool = True
    trace_exporter: Literal["none", "console", "otlp"] = "none"
    otlp_endpoint: str = ""
    service_name: str = "kgrag"


class ResilienceSettings(BaseModel):
    model_config = {"extra": "forbid"}

    max_attempts: int = Field(default=3, ge=1)
    base_delay_seconds: float = Field(default=0.4, gt=0)
    max_delay_seconds: float = Field(default=8.0, gt=0)
    jitter: float = Field(default=0.25, ge=0.0, le=1.0)
    breaker_failure_threshold: int = Field(default=5, ge=1)
    breaker_reset_seconds: float = Field(default=30.0, gt=0)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_nested_delimiter="__",
        extra="ignore",
        env_file=".env",
        env_file_encoding="utf-8",
    )

    env: Literal["dev", "test", "staging", "prod"] = "dev"
    corpus_dir: str = "data/corpus"
    embedding_provider: Literal["hashing", "openai"] = "hashing"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = Field(default=384, ge=32)

    chunk: ChunkSettings = ChunkSettings()
    extraction: ExtractionSettings = ExtractionSettings()
    resolution: ResolutionSettings = ResolutionSettings()
    graph: GraphSettings = GraphSettings()
    community: CommunitySettings = CommunitySettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    llm: LLMSettings = LLMSettings()
    auth: AuthSettings = AuthSettings()
    eval: EvalSettings = EvalSettings()
    observability: ObservabilitySettings = ObservabilitySettings()
    resilience: ResilienceSettings = ResilienceSettings()

    jwt_secret: SecretStr = SecretStr("dev-only-insecure-change-me")
    neo4j_password: SecretStr = SecretStr("dev-only-insecure-neo4j")
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    def resolved_path(self, path: str | Path) -> Path:
        candidate = Path(path)
        return candidate if candidate.is_absolute() else (REPO_ROOT / candidate)

    def insecure_defaults(self) -> list[str]:
        """Secrets unfit for production, reported by length and never by value.

        Two checks, because only the first is obvious. The prefix check catches
        the operator who never set the variable. The length check catches the
        one who set it to something memorable -- and for HMAC the key *is* the
        security parameter, so a short one is recovered offline from a single
        captured token.
        """
        problems: list[str] = []
        for name, value in (
            ("RAG_JWT_SECRET", self.jwt_secret.get_secret_value()),
            ("RAG_NEO4J_PASSWORD", self.neo4j_password.get_secret_value()),
        ):
            if value.startswith("dev-only"):
                problems.append(f"{name} is the insecure development default")
            elif name == "RAG_JWT_SECRET" and len(value.encode("utf-8")) < MIN_SECRET_BYTES:
                problems.append(
                    f"{name} is {len(value.encode('utf-8'))} bytes; HMAC keys must be at "
                    f"least {MIN_SECRET_BYTES} (RFC 7518 section 3.2). Generate one with "
                    "`python -c 'import secrets; print(secrets.token_urlsafe(32))'`"
                )
        return problems


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in overlay.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def build_settings(env: str | None = None, **overrides: Any) -> Settings:
    env = env or os.environ.get("RAG_ENV", "dev")
    layered = _deep_merge(
        _load_yaml(CONFIG_DIR / "base.yaml"), _load_yaml(CONFIG_DIR / f"{env}.yaml")
    )
    layered["env"] = env
    layered = _deep_merge(layered, overrides)
    settings = Settings(**layered)

    if settings.env == "prod":
        problems = settings.insecure_defaults()
        if problems:
            raise RuntimeError(
                "refusing to start in prod with development secrets:\n  - "
                + "\n  - ".join(problems)
            )
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return build_settings()
