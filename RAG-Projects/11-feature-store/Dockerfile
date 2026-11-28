# Two stages: build a wheel, then install it into a clean image.
#
# The second stage matters for this package specifically. A single-stage image
# built by copying the repository in would carry `configs/` and the golden set as
# loose files, and would therefore work for reasons the wheel does not share —
# hiding exactly the packaging mistake that breaks every non-checkout install.
# Installing the wheel here means the container tests what users get.

FROM python:3.11-slim AS build
WORKDIR /src
RUN pip install --no-cache-dir build==1.2.1
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY configs ./configs
RUN python -m build --wheel --outdir /dist

FROM python:3.11-slim
# Metadata a registry can show without pulling the layers.
LABEL org.opencontainers.image.title="fstore" \
      org.opencontainers.image.description="Point-in-time correct feature store" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FS_ENV=prod \
    FS_OBSERVABILITY__LOG_JSON=true

# Non-root, and created before the install so the layer cache does not depend on
# it. A feature service reads source data and writes a cache; it never needs root.
RUN useradd --create-home --uid 10001 fstore
WORKDIR /app
COPY --from=build /dist/*.whl /tmp/
RUN pip install --no-cache-dir /tmp/*.whl && rm /tmp/*.whl

# The online store lives on a volume: it is a cache, rebuildable with
# `fsctl materialise`, and baking it into an image would ship stale features.
RUN mkdir -p /var/lib/fstore && chown fstore:fstore /var/lib/fstore
VOLUME ["/var/lib/fstore"]
USER fstore

EXPOSE 8000
# Unauthenticated by design (see `api/app.py`): it returns freshness ages and
# reachability, never a feature value.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

ENTRYPOINT ["fsctl"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000", "--env", "prod"]
