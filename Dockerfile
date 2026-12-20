FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for Pillow / headless runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY .streamlit/config.toml .streamlit/config.toml
COPY tests/field_photos/ tests/field_photos/
COPY src/ src/
COPY data/advice.json data/advice.json
COPY models/ models/

# Pre-generate cached Hindi/English MP3s during image build (falls back to empty dir if offline)
RUN mkdir -p audio && (python src/generate_audio.py || true)

EXPOSE 8501

ENV STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    MPLCONFIGDIR=/tmp/matplotlib

CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0"]
