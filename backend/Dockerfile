FROM python:3.12-slim

RUN pip install --no-cache-dir uv==0.11.32
# Mem0 keeps a small local history file in MEM0_DIR
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 MEM0_DIR=/tmp/mem0

WORKDIR /app

# Extra model providers, see "optional-dependencies" in pyproject.toml.
# Example: --build-arg EXTRAS="aws google"
ARG EXTRAS=""
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-cache $(for extra in $EXTRAS; do echo "--extra $extra"; done)

COPY . .

RUN useradd --system app
USER app

EXPOSE 8000
# uvicorn also reads WEB_CONCURRENCY (number of workers)
CMD ["sh", "-c", "exec uvicorn src.main:app --host 0.0.0.0 --port ${PORT:-8000} --log-config logging_config.yaml"]
