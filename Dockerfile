FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AQUAOPS_MODEL_PATH=/app/models/model.joblib

WORKDIR /app

RUN apt-get update \
    && apt-get install --yes --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --system aquaops \
    && useradd --system --gid aquaops --create-home aquaops

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN python -m pip install --upgrade pip \
    && python -m pip install .

RUN mkdir -p /app/models \
    && chown -R aquaops:aquaops /app

USER aquaops

EXPOSE 8000

CMD ["uvicorn", "aquaops.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
