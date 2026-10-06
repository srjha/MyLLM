ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

# CPU-only PyTorch keeps the image around 1 GB instead of several GB of CUDA libraries.
# Override with --build-arg TORCH_INDEX_URL=... for a GPU build or a package mirror.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install torch --index-url ${TORCH_INDEX_URL}
COPY requirements.txt requirements-server.txt ./
RUN pip install -r requirements.txt -r requirements-server.txt

COPY myllm ./myllm
COPY server ./server
COPY scripts ./scripts
COPY *.py ./

ENV MODELS_DIR=/models DATASETS_DIR=/datasets
EXPOSE 8000
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
