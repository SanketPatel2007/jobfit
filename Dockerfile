FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies first so Docker caches this layer between code changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY app ./app
COPY .streamlit ./.streamlit
RUN pip install --no-deps .

# Run as a non-root user.
RUN useradd --create-home appuser
USER appuser

# docker-compose.yml mounts ./data here. Build the index before starting the container.
ENV JOBFIT_DATA_DIR=/app/data

EXPOSE 8000
# PORT is set by hosts such as Render; default to 8000 locally.
CMD ["sh", "-c", "uvicorn app.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
