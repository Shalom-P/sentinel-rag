# Slim image that runs the FULL offline stack out of the box, plus the
# qdrant-client so `docker compose up` can point it at a real Qdrant service.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    SENTINEL_DATA_DIR=/app/data
# ^ data lives outside the package, so a non-editable install can't infer its
#   location from __file__. Pin it to the copied /app/data so `sentinel eval`
#   and /eval/summary work in-container.

WORKDIR /app

# Dependencies first for better layer caching.
COPY requirements.txt ./
RUN pip install --upgrade pip && \
    pip install -r requirements.txt qdrant-client

# Project.
COPY pyproject.toml ./
COPY src ./src
COPY data/eval ./data/eval
RUN pip install .

EXPOSE 8000

# The pipeline auto-generates the deterministic corpus in memory on first request,
# so the service is ready immediately.
CMD ["sentinel", "serve", "--host", "0.0.0.0", "--port", "8000"]
