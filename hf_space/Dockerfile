FROM python:3.11-slim

# System deps: redis (job queue) + supervisor (runs all services in one container)
RUN apt-get update && apt-get install -y --no-install-recommends \
        redis-server supervisor \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces convention: run as a non-root user with UID 1000.
RUN useradd -m -u 1000 user
USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    ARTIFACT_DIR=/home/user/app/artifacts \
    REDIS_URL=redis://127.0.0.1:6379/0 \
    API_URL=http://127.0.0.1:8000 \
    LLM_PROVIDER=openai \
    OPENAI_BASE_URL=https://api.openai.com/v1 \
    OPENAI_MODEL=gpt-4o-mini
    # OPENAI_API_KEY is injected at runtime as a Hugging Face Space secret.

WORKDIR /home/user/app

# Install the CPU-only torch build first to avoid pulling the multi-GB CUDA wheels.
RUN pip install --no-cache-dir --user torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu

COPY --chown=user requirements-space.txt .
RUN pip install --no-cache-dir --user -r requirements-space.txt

# App code + the preprocessed dataset pickle in artifacts/
COPY --chown=user . /home/user/app

EXPOSE 7860
CMD ["supervisord", "-c", "/home/user/app/supervisord.conf"]
