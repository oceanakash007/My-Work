# Multi-stage build. The runtime image carries no build toolchain: a compiler in
# a production container is a gift to anyone who gets a shell in it.

FROM python:3.11-slim-bookworm AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
RUN pip install --upgrade pip && pip install .

# --------------------------------------------------------------------------- #

FROM python:3.11-slim-bookworm AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RAG_ENV=dev \
    RAG_STORE__PATH=/var/lib/rag/store/chunks.sqlite3 \
    RAG_TENANTS_PATH=/var/lib/rag/tenants.json \
    RAG_GOVERNANCE__AUDIT_PATH=/var/lib/rag/audit/audit.jsonl

RUN useradd --create-home --uid 10001 rag \
 && mkdir -p /var/lib/rag/store /var/lib/rag/audit \
 && chown -R rag:rag /var/lib/rag

COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --chown=rag:rag configs/ ./configs/
COPY --chown=rag:rag data/ ./data/
COPY --chown=rag:rag src/ ./src/
COPY --chown=rag:rag pyproject.toml README.md LICENSE eval_baseline.json ./

USER rag
EXPOSE 8000

# The audit log and the index both live here. The audit log in particular is
# the artefact a compliance review asks for, so it must outlive the container.
VOLUME ["/var/lib/rag"]

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=4).status==200 else 1)"

CMD ["ragctl", "serve", "--host", "0.0.0.0", "--port", "8000"]
