
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY configs/ ./configs/
COPY demo_samples/ ./demo_samples/
COPY pyproject.toml README.md ./

# Include only the trained model checkpoint folders
COPY artifacts/real_eval/lavdf_within_dataset/checkpoints/ ./artifacts/real_eval/lavdf_within_dataset/checkpoints/
COPY artifacts/real_eval/standalone_speech/checkpoints/ ./artifacts/real_eval/standalone_speech/checkpoints/
COPY artifacts/real_eval/standalone_image/checkpoints/ ./artifacts/real_eval/standalone_image/checkpoints/

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/src

EXPOSE 10000

CMD ["sh", "-c", "uvicorn deepfake_fusion.app:app --app-dir src --host 0.0.0.0 --port ${PORT:-10000}"]
