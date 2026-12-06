# Étape 1 : installation des dépendances dans un environnement isolé
FROM python:3.11-slim AS builder
WORKDIR /build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY requirements-api.txt .
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install -r requirements-api.txt

# Étape 2 : image finale légère, sans outils de build
FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app/src
RUN useradd --create-home --uid 10001 appuser
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY src ./src
COPY models/model.joblib ./models/model.joblib
COPY reports/evaluation.json ./reports/evaluation.json
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "churnguard.api.main:app", "--host", "0.0.0.0", "--port", "8000"]