"""Central configuration for AI4Industry 2026 Offline RAG System (v2)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    # Paths
    project_root: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = Path(os.getenv("DATA_DIR", str(Path(__file__).resolve().parent.parent / "data")))
    chunks_path: Path = Path(
        os.getenv(
            "CHUNKS_PATH",
            str(Path(__file__).resolve().parent.parent / "data" / "index" / "chunks.json"),
        )
    )
    parents_path: Path = Path(
        os.getenv(
            "PARENTS_PATH",
            str(Path(__file__).resolve().parent.parent / "data" / "index" / "parents.json"),
        )
    )
    embeddings_path: Path = Path(
        os.getenv(
            "EMBEDDINGS_PATH",
            str(Path(__file__).resolve().parent.parent / "data" / "index" / "embeddings.npy"),
        )
    )
    sample_questions_path: Path = Path(
        os.getenv(
            "SAMPLE_QUESTIONS_PATH",
            str(Path(__file__).resolve().parent.parent / "data" / "sample_questions.docx"),
        )
    )

    # Local OpenAI-compatible LLM server (internal vLLM on 127.0.0.1:8001 inside single container)
    vllm_base_url: str = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8001/v1")
    vllm_api_key: str = os.getenv("VLLM_API_KEY", "offline-local-key")
    llm_model: str = os.getenv("LLM_MODEL", "Qwen/Qwen3-4B")
    llm_timeout_sec: float = float(os.getenv("LLM_TIMEOUT_SEC", "60.0"))
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.0"))
    llm_top_p: float = float(os.getenv("LLM_TOP_P", "0.9"))
    llm_repetition_penalty: float = float(os.getenv("LLM_REPETITION_PENALTY", "1.03"))
    llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "512"))

    # v4-v6 SOTA Reasoning: Guided JSON (XGrammar), Hybrid Adaptive Thinking & Atomic Multi A/B
    enable_guided_json: bool = _env_bool("ENABLE_GUIDED_JSON", True)
    enable_atomic_multi: bool = _env_bool("ENABLE_ATOMIC_MULTI", False)
    confidence_threshold: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.0"))
    enable_self_consistency: bool = _env_bool("ENABLE_SELF_CONSISTENCY", False)
    consistency_samples: int = int(os.getenv("CONSISTENCY_SAMPLES", "3"))
    enable_parent_expansion: bool = _env_bool("ENABLE_PARENT_EXPANSION", True)
    parent_expand_top_n: int = int(os.getenv("PARENT_EXPAND_TOP_N", "2"))

    # Retrieval models (100% offline local weights)
    embed_model: str = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
    rerank_model: str = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
    enable_dense: bool = _env_bool("ENABLE_DENSE", True)
    enable_reranker: bool = _env_bool("ENABLE_RERANKER", True)
    device: str = os.getenv("DEVICE", "auto")  # auto | cuda | cpu

    # RAG Hyperparameters
    bm25_top_k: int = int(os.getenv("BM25_TOP_K", "28"))
    dense_top_k: int = int(os.getenv("DENSE_TOP_K", "28"))
    rerank_candidates: int = int(os.getenv("RERANK_CANDIDATES", "20"))
    final_top_k: int = int(os.getenv("FINAL_TOP_K", "6"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))

    # Server
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))
    team_name: str = os.getenv("TEAM_NAME", "Hibiscus Company")


settings = Settings()
