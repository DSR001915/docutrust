# DocuTrust backend image.
#
# Builds in "mock" provider mode by default (DOCUTRUST_PROVIDER_MODE=mock
# in docker-compose.yml) so `docker-compose up` works immediately with zero
# external API keys and zero model downloads.
#
# Installs requirements-mock.txt (fast, no torch/sentence-transformers/ragas)
# by default. To bake in real local models instead:
#   docker build --build-arg REQUIREMENTS_FILE=requirements.txt .
# and set DOCUTRUST_PROVIDER_MODE=local + LLM_PROVIDER=anthropic|ollama.
#
# Two stages: compilers live only in the build stage, so the final image
# ships without build-essential, and the app runs as an unprivileged user.

# ---- build stage: install dependencies into an isolated virtualenv ----------
FROM python:3.12-slim AS build

RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

ARG REQUIREMENTS_FILE=requirements-mock.txt
COPY requirements.txt requirements-mock.txt ./
RUN pip install --no-cache-dir -r ${REQUIREMENTS_FILE}

# ---- runtime stage ----------------------------------------------------------
FROM python:3.12-slim

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_HOST=0.0.0.0 \
    CHROMA_PERSIST_DIR=/app/data/chroma \
    HF_HOME=/app/data/hf-cache

RUN groupadd --system app && useradd --system --gid app --home-dir /app app

WORKDIR /app
COPY --from=build /opt/venv /opt/venv
COPY --chown=app:app backend/ ./backend/
COPY --chown=app:app frontend/ ./frontend/
COPY --chown=app:app sample_data/ ./sample_data/
COPY --chown=app:app scripts/ ./scripts/

# Writable data dir for the Chroma volume and the HuggingFace model cache.
RUN mkdir -p /app/data/chroma /app/data/hf-cache && chown -R app:app /app/data

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
