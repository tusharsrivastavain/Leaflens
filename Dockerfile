FROM python:3.11-slim-trixie AS agents
WORKDIR /app
ENV PIP_DEFAULT_TIMEOUT=180
ARG AI_AGENTS=1
COPY src/setup_agents.py src/
RUN --mount=type=cache,id=leaflens-qwen,target=/cache,sharing=locked \
    mkdir -p .leaflens && if [ "$AI_AGENTS" = "1" ]; then \
    pip install --no-cache-dir requests && LEAFLENS_BUILD_CACHE=/cache python src/setup_agents.py; fi

FROM python:3.11-slim-trixie AS scanner
WORKDIR /app
ENV PIP_DEFAULT_TIMEOUT=180 STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_FILE_WATCHER_TYPE=none \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
    LD_LIBRARY_PATH=/app/.leaflens/runtime/llama-b13565
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-docker.txt requirements-field.txt ./
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements-docker.txt
ARG FIELD_CHECK=1
COPY src/field_model.py src/setup_agents.py src/
RUN --mount=type=cache,id=leaflens-encoder,target=/cache,sharing=locked \
    if [ "$FIELD_CHECK" = "1" ]; then pip install --no-cache-dir -r requirements-field.txt && LEAFLENS_BUILD_CACHE=/cache python src/field_model.py; fi
COPY data/advice.json data/advice.json
COPY models/ models/
COPY src/advice.py src/generate_audio.py src/
RUN mkdir -p audio && (python src/generate_audio.py || true)
COPY .streamlit/config.toml .streamlit/config.toml
COPY tests/field_photos/ tests/field_photos/
COPY data/review/ data/review/
COPY src/ src/
COPY app.py .
RUN python -c "from src.infer import LeafClassifier; LeafClassifier()"

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.getenv('PORT','8501')+'/_stcore/health', timeout=3)"
CMD ["sh", "-c", "exec streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0"]

FROM scanner AS leaflens
COPY --from=agents /app/.leaflens/ .leaflens/
RUN if [ -d .leaflens/runtime ]; then .leaflens/runtime/llama-b13565/llama-server --version; fi
