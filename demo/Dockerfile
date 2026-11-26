# TAKA10 attention demo. Build context is the repository root (see demo/compose.yaml).
FROM python:3.11-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
COPY demo/requirements.txt /tmp/requirements.txt
RUN python -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
    && /opt/venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt

FROM python:3.11-slim
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    MAL_CLASS_ROOT=/app \
    MAL_CLASS_CONTAINER_PARSER=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
COPY --from=build /opt/venv /opt/venv
RUN useradd --system --uid 10001 --no-create-home demo
WORKDIR /app
COPY src/ /app/src/
COPY configs/ /app/configs/
COPY mappings/ /app/mappings/
COPY demo/ /app/demo/
COPY models/ember_hybrid3_sigstatic_nodrop_34k_d64_seed42_e15_conformal.pt /app/models/ember_hybrid3_sigstatic_nodrop_34k_d64_seed42_e15_conformal.pt
RUN chmod -R a+rX,a-w /app
USER demo
WORKDIR /app/demo
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4).status == 200 else 1)"
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
