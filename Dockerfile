# Production RAG App image for AI4Industry Challenge 2026 (L40S GPU + 100% Offline Runtime)
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface \
    TRANSFORMERS_CACHE=/root/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/root/.cache/huggingface

WORKDIR /app

# Install minimal system dependencies + 100% offline Vietnamese/English Tesseract OCR
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    tesseract-ocr \
    tesseract-ocr-vie \
    tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies (PyTorch CUDA already included in base image)
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

# Copy source code, pre-processed Knowledge Base index, and cropped original textbook pages (for instant PDF visual citations)
COPY src /app/src
COPY scripts /app/scripts
COPY data/index /app/data/index
COPY data/page_images /app/data/page_images
COPY data/sample_questions.docx /app/data/sample_questions.docx

# Optional build-arg to bake BGE-M3 & BGE-Reranker weights directly inside image for zero-network cold start
ARG PRELOAD_RETRIEVAL_MODELS=0
RUN if [ "$PRELOAD_RETRIEVAL_MODELS" = "1" ]; then \
      python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
                 SentenceTransformer('BAAI/bge-m3'); \
                 CrossEncoder('BAAI/bge-reranker-v2-m3')"; \
    fi

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=5 \
  CMD curl -f http://localhost:8000/api/health || exit 1

CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
