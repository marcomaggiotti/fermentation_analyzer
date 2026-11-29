FROM python:3.12-slim

# git: the detection engine is installed from GitHub.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY pyproject.toml README.md ./
COPY fermentation_analyzer ./fermentation_analyzer
RUN pip install --no-cache-dir .

ENV FERMENT_DATA_DIR=/data \
    DETECT_LAB_ENABLED=false \
    PORT=8080
VOLUME /data
EXPOSE 8080
CMD ["sh", "-c", "uvicorn fermentation_analyzer.web.app:app --host 0.0.0.0 --port ${PORT}"]
