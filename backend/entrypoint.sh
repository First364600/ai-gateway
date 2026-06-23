#!/bin/sh
set -e

# Seed providers + routes (idempotent, retries until the DB is reachable),
# then start the API. One `docker compose up` and the gateway is ready.
echo "[entrypoint] seeding gateway DB..."
PYTHONPATH=/app python seed.py

echo "[entrypoint] starting uvicorn (${GATEWAY_WORKERS:-1} worker(s)) on :8000"
exec uvicorn app.main:app \
    --host 0.0.0.0 \
    --port 8000 \
    --workers "${GATEWAY_WORKERS:-1}" \
    --proxy-headers \
    --forwarded-allow-ips "*"
