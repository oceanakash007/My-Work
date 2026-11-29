# CPU Jupyter environment for the Python projects.
#   docker compose up        -> http://localhost:8888
FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential git \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY requirements.txt .
RUN pip install -r requirements.txt

# Optional heavy extras (TensorFlow, OpenCV, Azure SDKs):
#   docker compose build --build-arg EXTRAS=1
ARG EXTRAS=0
COPY requirements-extra.txt .
RUN if [ "$EXTRAS" = "1" ]; then pip install -r requirements-extra.txt; fi

RUN useradd -m -u 1000 dev && chown -R dev /workspace
USER dev

EXPOSE 8888 8501 8000
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--ServerApp.token=", "--ServerApp.password="]
