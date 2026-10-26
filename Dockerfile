# Imagem de PRODUÇÃO: só serve a API (CPU). O treino é feito fora, no PC com GPU.
#   docker build -t detect-ofense-model .
#   docker run --rm -p 8000:8000 -e DETECT_API_KEY=segredo detect-ofense-model
# Leva junto os 3 modelos do ensemble (artifacts/neural/*, versionados no git) e a política (configs/).
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1     PIP_NO_CACHE_DIR=1     DETECT_MODEL=ensemble     DETECT_DEVICE=cpu

# PyTorch só-CPU primeiro (a versão padrão do PyPI traz CUDA, ~2 GB a mais).
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src ./src
COPY scripts ./scripts
COPY configs ./configs
COPY artifacts ./artifacts

# Sem root dentro do container.
RUN useradd --system --no-create-home detect
USER detect

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3   CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"
CMD ["python", "scripts/serve.py", "--host", "0.0.0.0", "--port", "8000"]
