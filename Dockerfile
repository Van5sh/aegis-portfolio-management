FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --default-timeout=120 --retries 10 -r requirements.txt

COPY . .

# Build the database at image build time so the container starts instantly.
# The build fails if any engineering invariant fails (non-zero exit).
RUN python -m src.cli simulate

EXPOSE 8501 8000
# Default: dashboard. Override with `docker run ... api` or `docker run ... test`.
COPY scripts/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["dashboard"]
