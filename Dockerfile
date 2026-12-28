FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
ENV UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock ./
COPY src/ ./src/
COPY data/evals/ ./data/evals/

# Install CPU-only PyTorch first to avoid multi-GB CUDA/triton wheels, then project deps
RUN uv pip install --system --no-cache --index-url https://download.pytorch.org/whl/cpu torch \
    && uv pip install --system --no-cache .

EXPOSE 8000

CMD ["uvicorn", "findoc.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
