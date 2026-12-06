FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CVLAB_DATA_DIR=/tmp/cvlab_data \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt requirements-models.txt ./

# Install CPU-only PyTorch first to keep the image small, then model and web dependencies.
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<3" "torchvision>=0.19,<1" \
    && pip install -r requirements-models.txt \
    && pip install "gunicorn>=23,<24"

COPY . .

RUN mkdir -p /tmp/cvlab_data && chmod 777 /tmp/cvlab_data

EXPOSE 7860

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 180 app:app"]
