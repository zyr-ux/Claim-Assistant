FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

COPY App-Backend/src ./App-Backend/src
COPY App-Backend/data ./App-Backend/data
COPY App-Backend/scripts ./App-Backend/scripts
COPY App-Frontend-Web/src ./App-Frontend-Web/src

RUN mkdir -p /app/App-Backend/storage /app/App-Backend/data/chroma /app/App-Frontend-Web/storage \
    && uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8123 8124

CMD ["uvicorn", "knowledge_hub.api.main:app", "--host", "0.0.0.0", "--port", "8123"]
