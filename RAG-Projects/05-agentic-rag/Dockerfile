# Two stages: build a wheel, then install it into a clean runtime image. The
# runtime image carries no build toolchain and no source tree.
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
    # from a wheel reports an empty corpus and no error at all.
    RAG_REPO_ROOT=/app \
    RAG_ENV=prod

WORKDIR /app
COPY --from=build /dist/*.whl /tmp/
RUN pip install --no-cache-dir /tmp/*.whl && rm /tmp/*.whl

# The data the image needs at runtime, and nothing else: no tests, no scripts.
COPY configs ./configs
COPY data ./data

RUN useradd --create-home --uid 10001 agent && chown -R agent:agent /app
USER agent

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "agentrag.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
