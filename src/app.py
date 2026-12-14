"""
FastAPI backend serving:
  - GET  /            -> 100% offline Competition Match Web UI (no CDN links)
  - GET  /api/health  -> System status (chunks, BM25, BGE-M3, Reranker, vLLM <=7B)
  - POST /api/parse   -> Auto-parse raw pasted MCQ into structured stem/options/type
  - POST /api/solve   -> Full Hybrid RAG + Router + Offline Python Calculator + <=7B LLM
  - POST /api/search  -> Direct fast textbook retrieval (sub-second verification)
  - GET  /api/samples -> Load sample questions from data/sample_questions.docx for smoke testing
"""

from __future__ import annotations

import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .config import settings
from .retriever import HybridRetriever
from .solver import OfflineRAGSolver, parse_raw_question

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

retriever = HybridRetriever(settings)
solver = OfflineRAGSolver(retriever, settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting AI4Industry 2026 Offline RAG Server...")
    try:
        retriever.load()
    except FileNotFoundError as e:
        logger.error("Index not loaded at startup: %s", e)
    yield


app = FastAPI(
    title="AI4Industry 2026 — Offline RAG Assistant (<=7B)",
    version="1.0.0",
    lifespan=lifespan,
)


class ParseRequest(BaseModel):
    raw_text: str
    question_type: str = "auto"


class SolveRequest(BaseModel):
    raw_text: str | None = None
    question: str | None = None
    options: dict[str, str] = Field(default_factory=dict)
    question_type: str = "auto"  # auto | single | multi | true_false
    force_calculator: bool | None = None
    use_voting: bool | None = None
    top_k: int | None = None


class SearchRequest(BaseModel):
    query: str
    top_k: int = 8


def _load_sample_docx(path: Path) -> list[dict[str, Any]]:
    """Parse sample_questions.docx strictly for UI smoke-testing (never used for hard-coding)."""
    if not path.exists():
        return []
    try:
        import zipfile
        import xml.etree.ElementTree as ET

        ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        with zipfile.ZipFile(path) as z:
            tree = ET.fromstring(z.read("word/document.xml"))
        lines = []
        for p in tree.iter(f"{ns}p"):
            txt = "".join(t.text for t in p.iter(f"{ns}t") if t.text).strip()
            if txt:
                lines.append(txt)
        blocks: list[str] = []
        cur: list[str] = []
        for ln in lines:
            if re.match(r"^Câu\s+\d+\.", ln) and cur:
                blocks.append("\n".join(cur))
                cur = [ln]
            else:
                cur.append(ln)
        if cur:
            blocks.append("\n".join(cur))
        return [{"id": i + 1, "raw_text": b} for i, b in enumerate(blocks)]
    except Exception as e:
        logger.warning("Could not parse sample docx: %s", e)
        return []


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    html_path = Path(__file__).parent / "static" / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health():
    llm_status = await solver.check_llm_health()
    return {
        "status": "ok" if len(retriever.chunks) > 0 else "degraded",
        "team": settings.team_name,
        "offline_mode": True,
        "chunks_loaded": len(retriever.chunks),
        "parents_loaded": len(retriever.parents),
        "bm25_ready": retriever.bm25_exact is not None,
        "dense_ready": retriever.dense_ready,
        "dense_model": settings.embed_model if retriever.dense_ready else None,
        "reranker_ready": retriever.reranker_ready,
        "rerank_model": settings.rerank_model if retriever.reranker_ready else None,
        "voting_enabled": settings.enable_self_consistency,
        "voting_samples": settings.consistency_samples,
        "device": retriever.device,
        "llm_model": settings.llm_model,
        "llm": llm_status,
    }


@app.post("/api/parse")
async def parse_endpoint(req: ParseRequest):
    parsed = parse_raw_question(req.raw_text, override_type=req.question_type)
    return {
        "question": parsed.question,
        "options": parsed.options,
        "question_type": parsed.question_type,
        "needs_calculation": parsed.needs_calculation,
    }


@app.post("/api/solve")
async def solve_endpoint(req: SolveRequest):
    if not retriever.chunks:
        raise HTTPException(status_code=503, detail="Knowledge base index is not loaded.")

    if req.raw_text and req.raw_text.strip():
        parsed = parse_raw_question(req.raw_text, override_type=req.question_type)
        question = parsed.question
        options = req.options if req.options else parsed.options
        q_type = parsed.question_type if req.question_type == "auto" else req.question_type
    elif req.question and req.question.strip():
        question = req.question.strip()
        options = req.options
        q_type = req.question_type
    else:
        raise HTTPException(status_code=400, detail="Provide either 'raw_text' or 'question'.")

    result = await solver.solve(
        question=question,
        options=options,
        question_type=q_type,
        force_calculator=req.force_calculator,
        use_voting=req.use_voting,
        top_k=req.top_k,
    )
    return result.to_dict()


@app.post("/api/search")
async def search_endpoint(req: SearchRequest):
    if not retriever.chunks:
        raise HTTPException(status_code=503, detail="Knowledge base index is not loaded.")
    results = retriever.retrieve(req.query, top_k=min(max(req.top_k, 1), 20))
    return {
        "query": req.query,
        "results": [
            {
                "chunk_id": r.chunk.chunk_id,
                "pdf_page": r.chunk.pdf_page,
                "book_page": r.chunk.book_page,
                "chapter": r.chunk.chapter,
                "section": r.chunk.section,
                "score": round(r.score, 4),
                "bm25_rank": r.bm25_rank,
                "dense_rank": r.dense_rank,
                "text": r.chunk.text,
            }
            for r in results
        ],
    }


@app.get("/api/samples")
async def samples_endpoint():
    return {"samples": _load_sample_docx(settings.sample_questions_path)}
