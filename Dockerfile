# Container for hosting adesk on Railway (see deploy/railway/README.md).
# One container runs the scheduled loop, the 5-minute watchdog and the dashboard.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# tzdata: market hours and the watchdog's weekday check are in America/New_York.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .

CMD ["bash", "deploy/railway/start.sh"]
