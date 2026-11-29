# Multi-stage: the wheel is built in one image and installed into a clean one,
# so the build toolchain never ships to production.
FROM python:3.11-slim AS build

WORKDIR /build
RUN pip install --no-cache-dir hatchling

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN python -m hatchling build -t wheel


FROM python:3.11-slim AS runtime

# libgl / libglib: pdfplumber renders pages through pdfminer and Pillow, which
# need them for the image work. Without these the image builds fine and fails
# at the first PDF -- the worst place to find out.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# A non-root user, created before the install so the layers it owns are fixed.
RUN useradd --create-home --uid 10001 multirag
WORKDIR /srv/multirag

COPY --from=build /build/dist/*.whl /tmp/
RUN pip install --no-cache-dir /tmp/*.whl && rm /tmp/*.whl

# configs/ and data/ are NOT in the wheel: configuration belongs to the
# deployment and the corpus belongs to the operator. They are copied here so
# the image runs out of the box with the sample corpus, and both are meant to
# be replaced by a mount.
COPY configs ./configs
COPY data ./data

ENV MM_REPO_ROOT=/srv/multirag \
    MM_ENV=staging \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

USER multirag

# Ingestion happens at startup, so the container is not ready the moment the
# port opens. /health reports the corpus, the golden set, the figure count and
# the signing secret -- everything that makes the difference between "running"
# and "able to answer".
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status == 200 else 1)"

EXPOSE 8000
CMD ["mr", "serve", "--env", "staging", "--host", "0.0.0.0", "--port", "8000"]
