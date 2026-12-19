FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for Pillow / headless runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY src/ src/
COPY data/advice.json data/advice.json
COPY models/ models/
COPY audio/ audio/

EXPOSE 8501

ENV STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    MPLCONFIGDIR=/tmp/matplotlib

CMD ["streamlit", "run", "app.py"]
