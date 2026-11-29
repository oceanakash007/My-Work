# Multi-stage: the build stage carries compilers and caches, the runtime stage
# carries neither. The difference is roughly 400 MB and, more importantly, a
# much smaller set of packages for a vulnerability scanner to find things in.

FROM python:3.11-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Dependencies before source: this layer is cached across every build that
# does not change pyproject.toml, which is almost all of them.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install .

# --------------------------------------------------------------------------- #

FROM python:3.11-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    RAG_ENV=prod

# A non-root user, created before the copy so the COPY can chown in one layer.
RUN useradd --create-home --uid 10001 docrag
WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=docrag:docrag configs ./configs
COPY --chown=docrag:docrag data ./data
COPY --chown=docrag:docrag src ./src
COPY --chown=docrag:docrag pyproject.toml eval_baseline.json ./

# The local store and manifest are written at runtime, so its directory must exist and be writable
# by the non-root user. Creating it here rather than relying on a volume mount
# means `docker run` with no volume still works.
RUN mkdir -p /app/var && chown -R docrag:docrag /app/var

USER docrag
EXPOSE 8000

# The healthcheck hits /health rather than TCP: the port is open long before
# the collection has opened, so a TCP check reports healthy while every query is
# still returning 503.
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

# `dr serve`, not a raw uvicorn command line. The CLI configures logging and
# tracing before the server starts; invoking uvicorn directly skips that, and
# the container then logs in uvicorn's format with no trace context.
CMD ["dr", "serve", "--host", "0.0.0.0", "--port", "8000"]
