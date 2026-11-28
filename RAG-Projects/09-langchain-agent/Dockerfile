# Multi-stage: the wheel is built in one image and installed into a clean one,
# so the build toolchain never ships to production.
FROM python:3.11-slim AS build

WORKDIR /build
RUN pip install --no-cache-dir hatchling

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN python -m hatchling build -t wheel


FROM python:3.11-slim AS runtime

# A non-root user, created before the install so the layers it owns are fixed.
RUN useradd --create-home --uid 10001 lcagent
WORKDIR /srv/lcagent

COPY --from=build /build/dist/*.whl /tmp/
RUN pip install --no-cache-dir /tmp/*.whl && rm /tmp/*.whl

# configs/ and data/ are NOT in the wheel: configuration belongs to the
# deployment and the corpus belongs to the operator. They are copied so the
# image runs out of the box, and both are meant to be replaced by a mount.
COPY configs ./configs
COPY data ./data

# The checkpoint store lives here, owned by the runtime user, and is meant to
# be a volume. Without a volume every restart loses every conversation -- which
# is not a crash, just an agent that has forgotten everyone.
RUN mkdir -p /srv/lcagent/var && chown -R lcagent:lcagent /srv/lcagent/var
VOLUME ["/srv/lcagent/var"]

ENV LCA_REPO_ROOT=/srv/lcagent \
    LCA_ENV=staging \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

USER lcagent

# The index is built at startup, so the container is not ready the moment the
# port opens. /health reports the corpus, the golden set, the tracing backend
# and the signing secret -- the difference between "running" and "able to
# answer".
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status == 200 else 1)"

EXPOSE 8000
CMD ["lca", "serve", "--env", "staging", "--host", "0.0.0.0", "--port", "8000"]
