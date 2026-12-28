# The app, uv and ffmpeg. Model libraries are installed later, into the /data volume.
FROM python:3.12-slim AS build
COPY app /src/app
RUN python -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir /src/app

FROM python:3.12-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
COPY --from=build /opt/venv /opt/venv
COPY web /srv/web
COPY worker /srv/worker
COPY sentences /srv/sentences

# A new named volume copies the ownership of /data, so it must be set before VOLUME.
RUN useradd --create-home --uid 10001 cyc && install -d -o cyc -g cyc /data

ENV CYC_DATA=/data \
    CYC_WEB_DIR=/srv/web \
    CYC_WORKER_DIR=/srv/worker \
    CYC_SENTENCES_DIR=/srv/sentences \
    UV_CACHE_DIR=/data/cache/uv \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
USER cyc
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/system', timeout=8)"]
CMD ["/opt/venv/bin/uvicorn", "cyc.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
