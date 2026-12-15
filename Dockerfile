# ==============================================================================
# All-in-One Production Image for AI4Industry Challenge 2026 — Hibiscus Company
# Single Service / Single Image: vLLM v0.9.1 (Qwen3-4B <=7B) + Hybrid RAG + UI
# ==============================================================================
FROM vllm/vllm-openai:v0.9.1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VLLM_NO_USAGE_STATS=1 \
    HF_HOME=/root/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/root/.cache/huggingface

WORKDIR /app

# Install minimal system dependencies + 100% offline Vietnamese/English Tesseract OCR
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    tesseract-ocr \
    tesseract-ocr-vie \
    tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

# Install lightweight RAG packages while STRICTLY pinning vLLM's exact torch/transformers versions!
RUN python3 -c "import transformers, torch; open('/tmp/constraints.txt','w').write(f'transformers=={transformers.__version__}\ntorch=={torch.__version__}\n')" \
    && pip install --no-cache-dir -c /tmp/constraints.txt \
       rank-bm25==0.2.2 \
       sentence-transformers==3.4.1 \
       python-multipart \
       httpx \
    && rm -f /tmp/constraints.txt \
    && python3 -c "import vllm, transformers, torch, sentence_transformers, rank_bm25, fastapi, uvicorn, httpx, PIL; \
       from transformers import Qwen3ForCausalLM; \
       print('SINGLE_IMAGE_OK:', vllm.__version__, transformers.__version__, torch.__version__)"

# Copy application source, 100%-VLM Knowledge Base index (903 chunks + 271 parents),
# and 271 compact WebP original textbook scans (23.7 MB) for <15ms visual PDF citations
COPY src /app/src
COPY scripts /app/scripts
COPY data/index /app/data/index
COPY data/page_images /app/data/page_images
COPY data/sample_questions.docx /app/data/sample_questions.docx

RUN chmod +x /app/scripts/entrypoint.sh && mkdir -p /app/data/index_cache

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=5 \
  CMD curl -sf http://localhost:8000/api/health || exit 1

# Explicitly override vllm/vllm-openai base ENTRYPOINT
ENTRYPOINT ["/app/scripts/entrypoint.sh"]
CMD []
