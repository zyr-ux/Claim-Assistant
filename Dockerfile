FROM python:3.12-slim AS base

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1

FROM base AS build

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_PYTHON_DOWNLOADS=never

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock .python-version ./
RUN CFLAGS="-std=gnu17 -Wno-error=incompatible-pointer-types" \
    uv sync --frozen --no-dev --no-install-project

COPY . .

RUN mkdir -p /app/App-Backend/storage /app/App-Backend/data/chroma /app/App-Frontend-Web/storage \
    && CFLAGS="-std=gnu17 -Wno-error=incompatible-pointer-types" uv sync --frozen --no-dev

FROM base AS runtime

COPY --from=build /app /app

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8123 8124

CMD ["uvicorn", "claim_assistant.api.main:app", "--host", "0.0.0.0", "--port", "8123"]
