# Two stages: build a wheel, then install it into a runtime image that carries
# no compiler and no build cache.
FROM python:3.11-slim AS build
WORKDIR /src
RUN pip install --no-cache-dir hatchling
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m hatchling build -t wheel

FROM python:3.11-slim AS runtime
# The package is installed WITHOUT its source tree, so nothing can resolve a
# path by walking up from __file__. RA_REPO_ROOT is what makes configs/ and
# data/ findable, and `ra` fails loudly if it is wrong rather than reporting an
# empty library — see tests/integration/test_cli_and_packaging.py.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    RA_REPO_ROOT=/app \
    RA_ENV=prod

WORKDIR /app
COPY --from=build /src/dist/*.whl /tmp/
RUN pip install --no-cache-dir /tmp/*.whl && rm /tmp/*.whl

# Runtime data: the layered configuration and the committed research library.
COPY configs ./configs
COPY data ./data

# A non-root user, and a writable directory for stored runs.
RUN useradd --create-home --uid 10001 agent \
    && mkdir -p /app/var \
    && chown -R agent:agent /app/var
USER agent

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"

CMD ["ra", "serve", "--env", "prod", "--host", "0.0.0.0", "--port", "8000"]
