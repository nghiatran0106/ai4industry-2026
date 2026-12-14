"""
FastAPI backend serving (v2.2 — Image OCR + Principled Tool-Calling Agent + Adaptive Voting):
  - GET  /                     -> 100% offline Competition Match Web UI (no CDN links)
  - GET  /api/health           -> System status (chunks, parents, BM25, BGE-M3, Reranker, Agent, OCR, vLLM)
  - POST /api/parse            -> Auto-parse raw pasted MCQ into structured stem/options/type
  - POST /api/ocr-question     -> Offline image OCR (multipart upload from camera/file) -> auto-parsed MCQ
  - POST /api/ocr-question-b64 -> Offline image OCR (base64 from Ctrl+V screenshot paste) -> auto-parsed MCQ
  - POST /api/solve            -> Supports mode="agent" (6-tool ReAct Agent) or mode="pipeline" (Adaptive Voting)
  - POST /api/search           -> Direct fast textbook retrieval (sub-second verification)
  - GET  /api/samples          -> Load sample questions from data/sample_questions.docx for smoke testing
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .agent import TechnicalRAGAgent
from .config import settings
from .ocr_image import decode_base64_image, ocr_question_image_bytes
from .pdf_citation import render_citation_crop
from .retriever import HybridRetriever
from .solver import OfflineRAGSolver, _serialize_retrieved, parse_raw_question

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

retriever = HybridRetriever(settings)
solver = OfflineRAGSolver(retriever, settings)
agent = TechnicalRAGAgent(retriever, settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting AI4Industry 2026 Offline RAG + Agent Server...")
    try:
        retriever.load()
        agent.refresh_tools()
    except FileNotFoundError as e:
        logger.error("Index not loaded at startup: %s", e)
    yield


app = FastAPI(
    title="AI4Industry 2026 — Hibiscus Company Offline RAG Agent (<=7B)",
    version="2.2.0",
    lifespan=lifespan,
)


class ParseRequest(BaseModel):
    raw_text: str
    question_type: str = "auto"


class ImageBase64Request(BaseModel):
    image_base64: str


class SolveRequest(BaseModel):
    raw_text: str | None = None
    question: str | None = None
    options: dict[str, str] = Field(default_factory=dict)
    question_type: str = "auto"  # auto | single | multi | true_false
    mode: str = "agent"  # agent | pipeline
    force_calculator: bool | None = None
    use_voting: bool | None = None
    session_id: str = "default"
    use_memory: bool = True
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
        "agent_ready": True,
        "ocr_ready": shutil.which("tesseract") is not None,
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


@app.post("/api/ocr-question")
async def ocr_question_upload(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty image upload.")
    res = ocr_question_image_bytes(data)
    return res.to_dict()


@app.post("/api/ocr-question-b64")
async def ocr_question_b64(req: ImageBase64Request):
    try:
        data = decode_base64_image(req.image_base64)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {e}")
    res = ocr_question_image_bytes(data)
    return res.to_dict()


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

    if req.mode == "agent":
        result, agent_trace = await agent.solve(
            question=question,
            options=options,
            question_type=q_type,
            force_calculator=req.force_calculator,
            top_k=req.top_k,
        )
        payload = result.to_dict()
        payload["agent_trace"] = agent_trace
        payload["mode"] = "agent"
        return payload

    result = await solver.solve(
        question=question,
        options=options,
        question_type=q_type,
        force_calculator=req.force_calculator,
        use_voting=req.use_voting,
        top_k=req.top_k,
    )
    payload = result.to_dict()
    payload["agent_trace"] = []
    payload["mode"] = "pipeline"
    return payload


@app.post("/api/solve/stream")
async def solve_stream_endpoint(req: SolveRequest):
    """Real-time SSE streaming endpoint: emits retrieval (<50ms) -> calc -> tokens -> done."""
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

    async def event_gen():
        async for ev_name, data in solver.solve_stream(
            question=question,
            options=options,
            question_type=q_type,
            force_calculator=req.force_calculator,
            top_k=req.top_k,
            session_id=req.session_id,
            use_memory=req.use_memory,
        ):
            yield f"event: {ev_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/page-crop/{pdf_page}")
async def page_crop_endpoint(
    pdf_page: int,
    line_start: int = 1,
    line_end: int = 12,
    total_lines: int = 30,
    book_page: str = "",
    full: int = 0,
):
    """Serve fast (<15ms) cropped original PDF textbook image with highlighted line range."""
    pages_dir = settings.data_dir / "page_images"
    img_bytes = render_citation_crop(
        pages_dir=pages_dir,
        pdf_page=pdf_page,
        line_start=line_start,
        line_end=line_end,
        total_lines=total_lines,
        book_page=book_page,
        full_page=bool(full),
    )
    if img_bytes is None:
        raise HTTPException(status_code=404, detail=f"Page image not found for PDF page {pdf_page}")
    return Response(
        content=img_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.delete("/api/session/{session_id}")
async def clear_session_endpoint(session_id: str):
    solver.context_mgr.clear_session(session_id)
    return {"cleared": True, "session_id": session_id}


@app.post("/api/search")
async def search_endpoint(req: SearchRequest):
    if not retriever.chunks:
        raise HTTPException(status_code=503, detail="Knowledge base index is not loaded.")
    results = retriever.retrieve(req.query, top_k=min(max(req.top_k, 1), 15))
    return {"query": req.query, "results": _serialize_retrieved(results)}


@app.get("/api/samples")
async def samples_endpoint():
    return {"samples": _load_sample_docx(settings.sample_questions_path)}
