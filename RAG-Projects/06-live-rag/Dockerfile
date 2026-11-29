# Two stages: build a wheel, then install it into a clean runtime image.
FROM python:3.11-slim AS build
WORKDIR /src
RUN pip install --no-cache-dir build
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m build --wheel --outdir /dist

FROM python:3.11-slim AS runtime
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    # Relative paths in the config resolve against this, not against the
    # virtualenv the wheel was installed into. Without it a container built
    # from a wheel reports an empty index and no error at all.
    LIVE_REPO_ROOT=/app \
    LIVE_ENV=prod

WORKDIR /app
COPY --from=build /dist/*.whl /tmp/
# The redis and qdrant extras are runtime dependencies for this image
# specifically: `prod` refuses to start with the in-memory bus or store.
RUN pip install --no-cache-dir "$(ls /tmp/*.whl)[redis,qdrant]" && rm /tmp/*.whl

COPY configs ./configs
COPY data ./data
COPY scripts ./scripts

RUN useradd --create-home --uid 10001 live && chown -R live:live /app
USER live

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=4).status == 200 else 1)"

# The API only. The ingestion worker runs as its own service (see
# docker-compose.yml): that separation is the reason the queue exists, and
# running them in one process would give it up.
CMD ["uvicorn", "liverag.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
