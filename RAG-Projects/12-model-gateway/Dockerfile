# Two stages: build a wheel, then install it into a clean image.
#
# The second stage matters for this package specifically. A single-stage image built
# by copying the repository in would carry `configs/`, `registry/` and the golden set
# as loose files, and would therefore work for reasons the wheel does not share —
# hiding exactly the packaging mistake that breaks every non-checkout install.
# Installing the wheel here means the container tests what users get.

FROM python:3.11-slim AS build
WORKDIR /src
RUN pip install --no-cache-dir build==1.2.1
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY configs ./configs
COPY registry ./registry
RUN python -m build --wheel --outdir /dist

FROM python:3.11-slim
LABEL org.opencontainers.image.title="mgate" \
      org.opencontainers.image.description="Model gateway with honest canary decisions" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MG_ENV=prod \
    MG_OBSERVABILITY__LOG_JSON=true

# Non-root, and created before the install so the layer cache does not depend on it.
# A gateway routes requests and scores them; it never needs root.
RUN useradd --create-home --uid 10001 mgate
WORKDIR /app
COPY --from=build /dist/*.whl /tmp/
RUN pip install --no-cache-dir /tmp/*.whl && rm /tmp/*.whl
USER mgate

EXPOSE 8000
# Unauthenticated by design (see `api/app.py`): it returns the deployment and whether
# anything has rolled back, never a prediction and never a feature.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

ENTRYPOINT ["mg"]
# `prod` runs `Settings._guard_prod` at startup, so a container configured into
# meaninglessness — the development signing key, a 20% margin, 500 planned looks —
# fails to start instead of serving quietly.
CMD ["serve", "--host", "0.0.0.0", "--port", "8000", "--env", "prod"]
