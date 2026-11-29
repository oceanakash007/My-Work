# Multi-stage: the wheel is built in one image and installed into a clean one,
# so the build toolchain never ships to production.
FROM python:3.11-slim AS build

WORKDIR /build
RUN pip install --no-cache-dir hatchling

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN python -m hatchling build -t wheel


FROM python:3.11-slim AS runtime

# libgl / libglib: pdfplumber renders pages through pdfminer and Pillow for the
# review UI's highlights, and both need them. Without these the image builds
# fine and fails on the first render -- the worst place to find out.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 docint
WORKDIR /srv/docint

COPY --from=build /build/dist/*.whl /tmp/
RUN pip install --no-cache-dir /tmp/*.whl && rm /tmp/*.whl

# configs/ belongs to the deployment and data/ to the operator. Both are copied
# so the image runs out of the box with the synthetic corpus, and both are meant
# to be replaced by a mount.
COPY configs ./configs
COPY data ./data

# The structured store and the AUDIT LOG live here. A volume is not optional:
# without one, every restart discards the record of who reviewed what, which is
# the one thing this system must never lose.
RUN mkdir -p /srv/docint/var && chown -R docint:docint /srv/docint/var
VOLUME ["/srv/docint/var"]

ENV DI_REPO_ROOT=/srv/docint \
    DI_ENV=staging \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

USER docint

# Ingestion and extraction happen at startup, so the container is not ready when
# the port opens. /health reports the corpus, the golden set, the audit chain and
# the signing secret -- the difference between "running" and "able to answer".
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status == 200 else 1)"

EXPOSE 8000
CMD ["di", "serve", "--env", "staging", "--host", "0.0.0.0", "--port", "8000"]
