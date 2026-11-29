# Multi-stage build.
#
# Stage 1 installs into a virtualenv so the runtime image carries no build
# toolchain. Stage 2 copies only that venv plus the source. The result is a
# smaller image and a smaller attack surface -- a compiler in a production
# container is a gift to anyone who gets a shell in it.

FROM python:3.11-slim-bookworm AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Dependency layer first: it changes far less often than the source, so an edit
# to a .py file does not invalidate the (slow) dependency install.
COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
RUN pip install --upgrade pip && pip install .

# --------------------------------------------------------------------------- #

FROM python:3.11-slim-bookworm AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RAG_ENV=dev \
    RAG_INDEX__DIR=/var/lib/rag/index

# Run as a non-root user. The index directory is the only writable path.
RUN useradd --create-home --uid 10001 rag \
 && mkdir -p /var/lib/rag/index \
 && chown -R rag:rag /var/lib/rag

COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --chown=rag:rag configs/ ./configs/
COPY --chown=rag:rag data/ ./data/
COPY --chown=rag:rag src/ ./src/
COPY --chown=rag:rag pyproject.toml README.md LICENSE ./

USER rag
EXPOSE 8000

# The index lives on a volume so it survives a container replacement; losing it
# means re-embedding the whole corpus, which on a real corpus costs real money.
VOLUME ["/var/lib/rag"]

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=4).status==200 else 1)"

# Use the project's own entry point rather than `uvicorn ...` directly: it
# installs structlog before the app starts, so startup logs are JSON too, and
# it passes log_config=None programmatically (uvicorn's CLI cannot express
# "no log config" -- `--log-config /dev/null` fails with "empty file").
CMD ["rag", "serve", "--host", "0.0.0.0", "--port", "8000"]
