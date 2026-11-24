FROM python:3.14-slim

LABEL org.opencontainers.image.source=https://github.com/Amarcode-Studios/Windlet.Training

WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=bind,from=ghcr.io/astral-sh/uv:0.11.14,source=/uv,target=/usr/local/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy \
    uv sync --frozen --no-dev --no-install-project --no-install-package triton \
        --no-python-downloads --compile-bytecode

COPY train.py model.py optimiser.py tokeniser.py generate.py ./

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=True \
    TORCH_DISABLE_NATIVE_JIT=1 \
    HOME=/tmp

USER 65534:65534
ENTRYPOINT ["python", "train.py"]
CMD ["--input-data-path", "/input/shakespeare.txt", "--output-dir", "/output"]
