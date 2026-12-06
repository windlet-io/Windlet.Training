FROM python:3.14-slim AS base

LABEL org.opencontainers.image.source=https://github.com/Amarcode-Studios/Windlet.Training

WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=bind,from=ghcr.io/astral-sh/uv:0.11.14,source=/uv,target=/usr/local/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy \
    uv sync --frozen --no-dev --no-install-project --no-install-package triton \
        --no-python-downloads --compile-bytecode

COPY fine_tune/models.json /opt/models/models.json
RUN /opt/venv/bin/python -c "import json; from huggingface_hub import snapshot_download; [snapshot_download(m['name'], revision=m['revision'], local_dir=f'/opt/models/{folder}', allow_patterns=['*.json', '*.safetensors', '*.txt', 'LICENSE']) for folder, m in json.load(open('/opt/models/models.json')).items()]" \
    && rm -rf /opt/models/*/.cache

COPY train.py model.py optimiser.py tokeniser.py generate.py score.py ./
COPY planted_bugs/__init__.py planted_bugs/lora.py ./planted_bugs/
COPY fine_tune/__init__.py fine_tune/train.py fine_tune/serve.py fine_tune/score.py ./fine_tune/
COPY serve/__init__.py serve/server.py ./serve/

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=True \
    TORCH_DISABLE_NATIVE_JIT=1 \
    HF_HUB_OFFLINE=1 \
    HOME=/tmp

USER 65534:65534

FROM base AS serve
EXPOSE 8080
ENTRYPOINT ["python", "-m", "fine_tune.serve", "--models-dir", "/opt/models", "--host", "0.0.0.0"]

FROM base AS train
ENTRYPOINT ["python", "-m", "fine_tune.train", "--models-dir", "/opt/models"]
CMD ["--input-data-path", "/input/examples.jsonl", "--output-dir", "/output", "--model", "qwen2.5-1.5b-instruct", "--steps", "200"]

FROM base AS score
ENTRYPOINT ["python", "-m", "fine_tune.score", "--models-dir", "/opt/models"]
CMD ["--output-dir", "/output"]
