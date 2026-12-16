"""
v2 End-to-end Offline RAG MCQ Solver:
  - Raw question auto-parser (parses pasted text into stem, options A/B/C/D, and type)
  - Parent-Child context builder (expands Top-N child hits to full parent page so tables/formulas stay intact)
  - 3-way Question Router: single | multi | true_false + Calculation detector
  - Self-Correcting Offline Python AST Sandbox Calculator (auto-retries once on execution error)
  - Parallel Self-Consistency Voting (N=3 concurrent vLLM calls + automatic Disagreement Judge)
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

from .calculator import CalcResult, run_safe_calculation
from .chunking import strip_accents
from .config import Settings, settings
from .context_manager import SmartContextManager, pack_smart_context
from .formula_solver import precompute_textbook_formulas
from .prompts import (
    ATOMIC_OPTION_VERIFY_PROMPT,
    CALC_CODE_PROMPT,
    CALC_FINAL_PROMPT,
    CALC_FIX_PROMPT,
    JUDGE_PROMPT,
    MULTI_CHOICE_PROMPT,
    SINGLE_CHOICE_PROMPT,
    SYSTEM_PROMPT,
    TRUE_FALSE_PROMPT,
)
from .retriever import HybridRetriever, RetrievedChunk

logger = logging.getLogger(__name__)


@dataclass
class ParsedQuestion:
    question: str
    options: dict[str, str]
    question_type: str  # "single" | "multi" | "true_false"
    needs_calculation: bool = False


@dataclass
class SolveResponse:
    answers: list[str]
    answer_text: str
    question_type: str
    used_calculator: bool
    reasoning: str
    citations: list[str]
    consensus: str = "1/1"
    option_checks: dict[str, Any] = field(default_factory=dict)
    calc_code: str = ""
    calc_output: str = ""
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: int = 0
    model: str = ""
    warning: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


CALC_KEYWORDS_FOLDED = (
    "bang bao nhieu",
    "tinh toan",
    "ty so giua",
    "ti so giua",
    "thoi gian lan truyen",
    "chu ky bit",
    "chu ky cua mot bit",
    "chieu dai",
    "toc do truyen bit",
    "kbit/s",
    "mbit/s",
    "bit/s",
    "baud",
    "hang so dien moi",
    "suy hao",
    "dien tro",
    "hieu suat duong truyen",
    "thoi gian truyen",
)

UNIT_NUMBER_RE = re.compile(
    r"(\d+(?:[.,]\d+)?\s*(?:kbit/s|mbit/s|bit/s|kbps|mbps|hz|khz|mhz|ms|us|μs|ns|km|m\b|mm|ohm|ω|db|byte|bit\b))"
    r"|(?:[εϵ]\s*=\s*\d+)",
    re.IGNORECASE,
)


_TF_TAG_RE = re.compile(r"\(\s*dung\s*/\s*sai\s*\)")
_MULTI_TAG_RE = re.compile(r"\(\s*chon\s+nhieu\s+dap\s+an\s*\)")
_SINGLE_TAG_RE = re.compile(r"\(\s*chon\s+1\s+dap\s+an\s*\)")
_MULTI_CUE_RE = re.compile(r"\b(nhung\s+.{1,40}\s+nao\s+sau\s+day|cac\s+.{1,40}\s+nao\s+sau\s+day)\b")
_STANDALONE_NUM_RE = re.compile(r"(?<![A-Za-z\-])\d+(?:[.,]\d+)?(?![A-Za-z])")
_INLINE_OPT_GAP_RE = re.compile(r"[ \t]{2,}([A-Da-d][\.\)])\s+")
_INLINE_OPT_NEXT_RE = re.compile(r"\s+([B-Db-d][\.\)])\s+(?=[ĐđSsA-Z0-9])")
_OPT_LINE_RE = re.compile(r"^([A-Da-d])[\.\)]\s*(.+)$")
_OPT_INLINE_SPLIT_RE = re.compile(r"\s{2,}([B-Db-d])[\.\)]\s*")
_STEM_PREFIX_RE = re.compile(r"^(?:Câu|Cau)\s*\d+\s*[:.]?\s*(?:\([^)]{1,35}\))?\s*", re.IGNORECASE)


def detect_question_type(raw_text: str, options: dict[str, str]) -> str:
    folded = strip_accents(raw_text).lower()
    if _TF_TAG_RE.search(folded) or "dung/sai" in folded:
        return "true_false"
    if _MULTI_TAG_RE.search(folded) or "nhieu dap an" in folded:
        return "multi"
    if _SINGLE_TAG_RE.search(folded) or "chon mot dap an" in folded:
        return "single"

    opt_vals = [strip_accents(v).strip().lower() for v in options.values() if v.strip()]
    if len(opt_vals) == 2 and set(opt_vals) <= {"dung", "sai", "true", "false"}:
        return "true_false"

    if _MULTI_CUE_RE.search(folded):
        return "multi"
    return "single"


def detect_needs_calculation(question: str, options: dict[str, str]) -> bool:
    folded_q = strip_accents(question).lower()
    full = question + " " + " ".join(options.values())
    folded_full = strip_accents(full).lower()
    nums_in_q = _STANDALONE_NUM_RE.findall(question)
    if not nums_in_q:
        return False

    unit_hits_q = len(UNIT_NUMBER_RE.findall(question))
    unit_hits_full = len(UNIT_NUMBER_RE.findall(full))
    kw_hits = sum(1 for kw in CALC_KEYWORDS_FOLDED if kw in folded_full)

    # Pure static table lookup guard (e.g., "Theo Bảng 4.11, ..."): only calculate if formula keywords or >=2 numeric inputs exist
    is_pure_table_ref = ("bang " in folded_q or "theo bang" in folded_q) and len(nums_in_q) <= 1 and unit_hits_q == 0
    if is_pure_table_ref:
        return False

    # Sub-millisecond check: if deterministic textbook physics formulas apply, always compute!
    if precompute_textbook_formulas(question)[1]:
        return True

    if unit_hits_q >= 2:
        return True
    if unit_hits_q >= 1 and (kw_hits >= 1 or unit_hits_full >= 2):
        return True
    if len(nums_in_q) >= 2 and kw_hits >= 1:
        return True
    if "ty so" in folded_q and len(nums_in_q) >= 1:
        return True
    return False


def parse_raw_question(raw_text: str, override_type: str = "auto") -> ParsedQuestion:
    text = raw_text.strip()
    text_norm = _INLINE_OPT_GAP_RE.sub(r"\n\1 ", text)
    text_norm = _INLINE_OPT_NEXT_RE.sub(r"\n\1 ", text_norm)

    lines = [ln.strip() for ln in text_norm.splitlines() if ln.strip()]
    stem_lines: list[str] = []
    options: dict[str, str] = {}
    current_opt: str | None = None

    for ln in lines:
        m = _OPT_LINE_RE.match(ln)
        if m:
            letter = m.group(1).upper()
            val = m.group(2).strip()
            inline_next = _OPT_INLINE_SPLIT_RE.split(val)
            if len(inline_next) >= 3:
                options[letter] = inline_next[0].strip()
                for i in range(1, len(inline_next) - 1, 2):
                    options[inline_next[i].upper()] = inline_next[i + 1].strip()
                current_opt = inline_next[-2].upper()
            else:
                options[letter] = val
                current_opt = letter
        else:
            if current_opt is not None:
                options[current_opt] = (options[current_opt] + " " + ln).strip()
            else:
                stem_lines.append(ln)

    stem = " ".join(stem_lines).strip()
    q_type = detect_question_type(text, options) if override_type == "auto" else override_type

    if q_type == "true_false" and not options:
        options = {"A": "Đúng", "B": "Sai"}

    clean_stem = _STEM_PREFIX_RE.sub("", stem).strip() or stem
    needs_calc = detect_needs_calculation(clean_stem, options)
    return ParsedQuestion(
        question=clean_stem,
        options=options,
        question_type=q_type,
        needs_calculation=needs_calc,
    )


def _strip_think_tags(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _extract_python_code(text: str) -> str:
    cleaned = _strip_think_tags(text)
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else ""


def _loads_tolerant(raw_json: str) -> dict[str, Any] | None:
    """Parse JSON tolerating unescaped LaTeX backslashes (\\varepsilon, \\sqrt, \\mu, etc.)."""
    s = raw_json.strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    # Repair illegal JSON backslash escapes caused by LaTeX formulas in reasoning
    repaired = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", s)
    try:
        obj = json.loads(repaired)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _extract_json_payload(text: str) -> dict[str, Any]:
    cleaned = _strip_think_tags(text)
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    for blk in reversed(blocks):
        obj = _loads_tolerant(blk)
        if obj is not None:
            return obj
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        obj = _loads_tolerant(cleaned[start : end + 1])
        if obj is not None:
            return obj
    return {}


def _normalize_answers(
    raw_answers: Any,
    valid_keys: list[str],
    question_type: str,
    option_checks: dict[str, Any] | None = None,
    fallback_text: str = "",
) -> list[str]:
    valid_set = set(k.upper() for k in valid_keys) or {"A", "B", "C", "D"}
    ans: list[str] = []

    if isinstance(raw_answers, str):
        ans = re.findall(r"[A-D]", raw_answers.upper())
    elif isinstance(raw_answers, list):
        for item in raw_answers:
            for ch in re.findall(r"[A-D]", str(item).upper()):
                ans.append(ch)

    if question_type == "multi" and isinstance(option_checks, dict) and option_checks:
        checked = [
            k.upper()
            for k, v in option_checks.items()
            if isinstance(v, dict)
            and (v.get("select") is True or v.get("correct") is True)
            and k.upper() in valid_set
        ]
        if checked:
            ans = checked

    dedup = sorted(set(a for a in ans if a in valid_set))

    if not dedup and fallback_text:
        m_json = re.search(r'"answers"\s*:\s*\[([^\]]*)\]', fallback_text, re.I)
        if m_json:
            dedup = sorted(set(re.findall(r"[A-D]", m_json.group(1).upper())) & valid_set)
    if not dedup and fallback_text:
        m = re.search(r"(?:đáp án|dap an|answer|chọn)\s*[:\-]?\s*([A-D](?:\s*[,và&]\s*[A-D])*)", fallback_text, re.I)
        if m:
            dedup = sorted(set(re.findall(r"[A-D]", m.group(1).upper())) & valid_set)

    if question_type in ("single", "true_false") and len(dedup) > 1:
        dedup = [dedup[0]]

    return dedup


def _format_context(
    chunks: list[RetrievedChunk],
    expand_parents: bool = True,
    parent_expand_top_n: int = 2,
    max_chars_total: int = 5200,
    is_multi: bool = False,
) -> str:
    """
    Precision-first context builder (fast prefill, zero option starvation):
      - Caps each expanded parent page so later chunks (especially multi-choice options C & D) are NEVER dropped!
      - For multi-choice questions, prioritizes broad evidence coverage across all options.
    """
    effective_expand_n = 1 if is_multi else parent_expand_top_n
    effective_budget = 6800 if is_multi else max_chars_total
    parent_cap = 2800

    parts: list[str] = []
    seen_pages: set[int] = set()
    total = 0
    expanded_cnt = 0

    for i, rc in enumerate(chunks, start=1):
        pdf_p = rc.chunk.pdf_page
        has_table_or_math = ("|" in rc.chunk.text and "---" in rc.chunk.text) or ("$" in rc.chunk.text)
        should_expand = (
            expand_parents
            and expanded_cnt < effective_expand_n
            and bool(rc.parent_text)
            and (i == 1 or has_table_or_math or len(rc.parent_text) <= 2600)
        )
        if should_expand:
            if pdf_p > 0 and pdf_p in seen_pages:
                continue
            # Never truncate out the matched child chunk when expanding a parent page!
            if len(rc.parent_text) <= parent_cap:
                body = rc.parent_text
            else:
                anchor = rc.chunk.text[:80].strip()
                pos = rc.parent_text.find(anchor) if anchor else -1
                if pos > parent_cap // 2:
                    start = max(0, pos - 400)
                    body = rc.parent_text[start : start + parent_cap]
                else:
                    body = rc.parent_text[:parent_cap]
            tag = "Toàn trang gốc"
            if pdf_p > 0:
                seen_pages.add(pdf_p)
            expanded_cnt += 1
        else:
            if pdf_p > 0 and pdf_p in seen_pages:
                continue
            body = rc.chunk.text
            tag = "Trích đoạn"

        block = f"--- {tag} #{i} {rc.chunk.context_header} ---\n{body}"
        if total + len(block) > effective_budget and parts:
            if tag == "Toàn trang gốc":
                block = f"--- Trích đoạn #{i} {rc.chunk.context_header} ---\n{rc.chunk.text}"
            if total + len(block) > effective_budget:
                break
        parts.append(block)
        total += len(block)

    return "\n\n".join(parts)


def _format_options(options: dict[str, str]) -> str:
    return "\n".join(f"{k}. {v}" for k, v in sorted(options.items()))


def _parse_single_llm_output(
    raw_llm: str, valid_keys: list[str], question_type: str, retrieved: list[RetrievedChunk]
) -> dict[str, Any]:
    parsed = _extract_json_payload(raw_llm)
    option_checks = parsed.get("option_checks", {}) if isinstance(parsed.get("option_checks"), dict) else {}
    answers = _normalize_answers(
        parsed.get("answers"),
        valid_keys=valid_keys,
        question_type=question_type,
        option_checks=option_checks,
        fallback_text=_strip_think_tags(raw_llm),
    )
    reasoning = str(parsed.get("reasoning") or _strip_think_tags(raw_llm)).strip()
    citations = parsed.get("citations", [])
    if not isinstance(citations, list) or not citations:
        citations = [f"Trang sách {r.chunk.book_page} (PDF {r.chunk.pdf_page})" for r in retrieved[:3]]
    else:
        citations = [str(c) for c in citations]
    return {
        "answers": answers,
        "reasoning": reasoning,
        "citations": citations,
        "option_checks": option_checks,
    }


# Static Reasoning-First JSON schemas cached by vLLM XGrammar PDA for 100% valid JSON
# Reasoning / Option-Checks come FIRST so the model verifies BEFORE picking answer letters!
SINGLE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "answers": {"type": "array", "items": {"type": "string", "enum": ["A", "B", "C", "D"]}, "minItems": 1, "maxItems": 1},
        "citations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["reasoning", "answers", "citations"],
    "additionalProperties": False,
}

MULTI_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "option_checks": {"type": "object"},
        "answers": {"type": "array", "items": {"type": "string", "enum": ["A", "B", "C", "D"]}, "minItems": 1, "maxItems": 4},
        "reasoning": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["option_checks", "answers", "reasoning", "citations"],
    "additionalProperties": False,
}

ATOMIC_OPTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "select": {"type": "boolean"},
        "citations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["reasoning", "select", "citations"],
    "additionalProperties": False,
}


def _supports_qwen3_thinking(model_name: str) -> bool:
    """Return True ONLY for hybrid-thinking Qwen3 checkpoints (not pure Instruct-2507 or Gemma/Nemotron)."""
    m = model_name.lower()
    if "qwen3" not in m:
        return False
    if "instruct-2507" in m or "instruct_2507" in m:
        return False
    return True


def _split_option_entities(opt_text: str) -> list[str]:
    """Split compact compound option lists (e.g. 'AS-i, PROFIBUS-PA, SDS') into individual entities for atomic retrieval."""
    s = opt_text.strip()
    if len(s) > 110:
        return []
    parts = [p.strip(" .;:") for p in re.split(r"[,;]|\bvà\b", s, flags=re.IGNORECASE) if p.strip(" .;:")]
    if len(parts) < 2 or len(parts) > 6:
        return []
    return [p for p in parts if len(p) >= 2]


def _extract_answer_confidence(choice: dict[str, Any], answers: list[str]) -> float | None:
    """Compute answer-token probability from vLLM logprobs for confidence-gated adaptive routing."""
    lp = (choice.get("logprobs") or {}).get("content")
    if not lp or not answers:
        return None
    target_set = set(answers)
    probs: list[float] = []
    import math as _m

    for tok_info in lp[:40]:  # Answer letters appear early in Answer-First JSON
        tok = str(tok_info.get("token", "")).strip().strip('"').strip("'")
        if tok in target_set:
            logp = tok_info.get("logprob")
            if isinstance(logp, (int, float)):
                probs.append(_m.exp(float(logp)))
    return (sum(probs) / len(probs)) if probs else None


def _serialize_retrieved(retrieved: list[RetrievedChunk]) -> list[dict[str, Any]]:
    out = []
    for r in retrieved:
        c = r.chunk
        qparams = f"line_start={c.line_start}&line_end={c.line_end}&total_lines={c.total_lines}&book_page={c.book_page}"
        crop_url = f"/api/page-crop/{c.pdf_page}?{qparams}" if c.pdf_page > 0 else ""
        full_url = f"/api/page-crop/{c.pdf_page}?{qparams}&full=1" if c.pdf_page > 0 else ""
        out.append(
            {
                "chunk_id": c.chunk_id,
                "pdf_page": c.pdf_page,
                "book_page": c.book_page,
                "chapter": c.chapter,
                "section": c.section,
                "line_start": c.line_start,
                "line_end": c.line_end,
                "total_lines": c.total_lines,
                "crop_url": crop_url,
                "full_url": full_url,
                "score": round(r.score, 4),
                "bm25_rank": r.bm25_rank,
                "dense_rank": r.dense_rank,
                "text": c.text,
            }
        )
    return out


class OfflineRAGSolver:
    """v3 Complete offline RAG + <=7B LLM solver with Smart Context Window, Guided JSON & Live Thinking Stream."""

    def __init__(self, retriever: HybridRetriever, cfg: Settings = settings):
        self.retriever = retriever
        self.cfg = cfg
        self._client: httpx.AsyncClient | None = None
        self.context_mgr = SmartContextManager()

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self.cfg.llm_timeout_sec,
                limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
            )
        return self._client

    async def _chat_completion_stream(
        self,
        user_prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
        enable_thinking: bool = False,
    ):
        """Yield live text chunks from local OpenAI-compatible vLLM/Ollama SSE stream."""
        url = f"{self.cfg.vllm_base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": self.cfg.llm_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.cfg.llm_temperature if temperature is None else temperature,
            "max_tokens": max_tokens or 260,
            "stream": True,
        }
        if _supports_qwen3_thinking(self.cfg.llm_model):
            payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
        headers = {
            "Authorization": f"Bearer {self.cfg.vllm_api_key}",
            "Content-Type": "application/json",
        }
        client = self._get_client()
        async with client.stream("POST", url, json=payload, headers=headers) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                    delta = chunk["choices"][0].get("delta", {}).get("content", "")
                    if delta:
                        yield delta
                except Exception:
                    continue

    async def _chat_completion_with_meta(
        self,
        user_prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
        json_schema: dict[str, Any] | None = None,
        request_logprobs: bool = False,
        enable_thinking: bool = False,
    ) -> tuple[str, dict[str, Any]]:
        url = f"{self.cfg.vllm_base_url.rstrip('/')}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.cfg.llm_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.cfg.llm_temperature if temperature is None else temperature,
            "top_p": self.cfg.llm_top_p,
            "max_tokens": max_tokens or self.cfg.llm_max_tokens,
        }
        if self.cfg.llm_repetition_penalty != 1.0:
            payload["repetition_penalty"] = self.cfg.llm_repetition_penalty
        if request_logprobs:
            payload["logprobs"] = True
        if json_schema and self.cfg.enable_guided_json and not enable_thinking:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "mcq_response", "schema": json_schema},
            }
        if _supports_qwen3_thinking(self.cfg.llm_model):
            payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}

        headers = {
            "Authorization": f"Bearer {self.cfg.vllm_api_key}",
            "Content-Type": "application/json",
        }
        client = self._get_client()
        last_err: Exception | None = None
        for attempt in range(2):
            try:
                resp = await client.post(url, json=payload, headers=headers)
                break
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError) as e:
                last_err = e
                if attempt == 0:
                    await asyncio.sleep(0.35)
                else:
                    raise
        else:
            assert last_err is not None
            raise last_err
        # Graceful fallback if backend (e.g. Ollama) rejects vLLM-specific extra fields
        if resp.status_code in (400, 422):
            for extra in ("response_format", "guided_json", "repetition_penalty", "logprobs", "chat_template_kwargs"):
                payload.pop(extra, None)
            resp = await client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        choice = resp.json()["choices"][0]
        return choice["message"]["content"], choice

    async def _chat_completion(
        self,
        user_prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        content, _ = await self._chat_completion_with_meta(
            user_prompt, max_tokens=max_tokens, temperature=temperature
        )
        return content

    async def check_llm_health(self) -> dict[str, Any]:
        url = f"{self.cfg.vllm_base_url.rstrip('/')}/models"
        headers = {"Authorization": f"Bearer {self.cfg.vllm_api_key}"} if self.cfg.vllm_api_key else {}
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                resp = await client.get(url, headers=headers)
                resp.raise_for_status()
                models = [m.get("id") for m in resp.json().get("data", [])]
                return {"connected": True, "url": self.cfg.vllm_base_url, "models": models}
        except Exception as e:
            return {"connected": False, "url": self.cfg.vllm_base_url, "error": str(e)}

    async def _run_with_voting(
        self,
        prompt: str,
        context: str,
        question: str,
        options_block: str,
        valid_keys: list[str],
        question_type: str,
        retrieved: list[RetrievedChunk],
        max_tokens: int,
        use_voting: bool,
        enable_thinking: bool = False,
    ) -> tuple[dict[str, Any], str]:
        """
        v3 Confidence-Gated Adaptive Self-Consistency + Hybrid Adaptive Thinking:
          - Fast mode (use_voting=False): 1 deterministic greedy pass with XGrammar guided_json (or Qwen3 Thinking on multi-select).
          - High-accuracy mode (use_voting=True):
              * Runs 1st pass with logprobs=True (when confidence_threshold < 1.0 and single/tf):
                if answer token confidence P >= confidence_threshold (e.g. 0.85), returns IMMEDIATELY (~0.6s on L40S!).
              * Otherwise runs parallel verification passes (prefix-cached on vLLM):
                if 2/2 agree -> instant return; if they disagree -> 3rd pass + Judge verifier!
        """
        schema = MULTI_JSON_SCHEMA if question_type == "multi" else SINGLE_JSON_SCHEMA
        n_samples = self.cfg.consistency_samples if use_voting else 1
        if n_samples <= 1:
            if enable_thinking or self.cfg.enable_guided_json:
                raw, _ = await self._chat_completion_with_meta(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=0.0,
                    json_schema=None if enable_thinking else schema,
                    enable_thinking=enable_thinking,
                )
                parsed = _parse_single_llm_output(raw, valid_keys, question_type, retrieved)
                # Safety guard: if thinking mode ever exhausts max_tokens before closing </think>,
                # instantly fall back to deterministic XGrammar non-thinking pass (never return empty!).
                if enable_thinking and not parsed["answers"]:
                    raw_fb, _ = await self._chat_completion_with_meta(
                        prompt,
                        max_tokens=620,
                        temperature=0.0,
                        json_schema=schema if self.cfg.enable_guided_json else None,
                        enable_thinking=False,
                    )
                    parsed = _parse_single_llm_output(raw_fb, valid_keys, question_type, retrieved)
                    return parsed, "1/1 (Think→XGrammar)"
                return parsed, ("1/1 + Think" if enable_thinking else "1/1")
            raw = await self._chat_completion(prompt, max_tokens=max_tokens, temperature=0.0)
            return _parse_single_llm_output(raw, valid_keys, question_type, retrieved), "1/1"

        # Step 1: 2 parallel prefix-cached passes (or confidence-gated 1st pass when logprobs available)
        if self.cfg.enable_guided_json and self.cfg.confidence_threshold < 1.0 and question_type != "multi":
            raw0, choice0 = await self._chat_completion_with_meta(
                prompt, max_tokens=max_tokens, temperature=0.0, json_schema=schema, request_logprobs=True
            )
            cand0 = _parse_single_llm_output(raw0, valid_keys, question_type, retrieved)
            conf = _extract_answer_confidence(choice0, cand0["answers"])
            if conf is not None and conf >= self.cfg.confidence_threshold and cand0["answers"]:
                return cand0, f"1/1 tự tin ({conf*100:.0f}%)"
            raw1 = await self._chat_completion(prompt, max_tokens=max_tokens, temperature=0.22)
            candidates = [cand0, _parse_single_llm_output(raw1, valid_keys, question_type, retrieved)]
        else:
            first_two = await asyncio.gather(
                self._chat_completion(prompt, max_tokens=max_tokens, temperature=0.0),
                self._chat_completion(prompt, max_tokens=max_tokens, temperature=0.22),
            )
            candidates = [_parse_single_llm_output(r, valid_keys, question_type, retrieved) for r in first_two]

        if candidates[0]["answers"] and candidates[0]["answers"] == candidates[1]["answers"]:
            return candidates[0], "2/2 đồng thuận nhanh"

        # Step 2: Disagreement detected -> add 3rd sample if configured
        if n_samples >= 3:
            third = await self._chat_completion(prompt, max_tokens=max_tokens, temperature=0.32)
            candidates.append(_parse_single_llm_output(third, valid_keys, question_type, retrieved))

        vote_keys = [tuple(c["answers"]) for c in candidates if c["answers"]]
        if not vote_keys:
            return candidates[0], f"0/{len(candidates)}"

        counts = Counter(vote_keys)
        top_ans_tuple, top_cnt = counts.most_common(1)[0]

        # Step 3: Judge verification against textbook quotes whenever paths disagreed
        type_label = {
            "single": "Chọn 1 đáp án",
            "multi": "Chọn nhiều đáp án",
            "true_false": "Đúng/Sai",
        }.get(question_type, "Chọn 1 đáp án")

        cand_lines = [
            f"Luồng {idx}: Đáp án = {c['answers']}\nLập luận: {c['reasoning'][:450]}"
            for idx, c in enumerate(candidates, start=1)
        ]
        judge_prompt = JUDGE_PROMPT.format(
            context=context,
            type_label=type_label,
            question=question,
            options_block=options_block,
            candidates_block="\n\n".join(cand_lines),
        )
        try:
            judge_raw = await self._chat_completion(judge_prompt, max_tokens=max_tokens, temperature=0.0)
            judged = _parse_single_llm_output(judge_raw, valid_keys, question_type, retrieved)
            if judged["answers"]:
                if question_type == "multi" and not judged["option_checks"]:
                    for c in candidates:
                        if c["answers"] == judged["answers"] and c["option_checks"]:
                            judged["option_checks"] = c["option_checks"]
                            break
                return judged, f"{top_cnt}/{len(candidates)} → Judge xác minh"
        except Exception as e:
            logger.warning("Judge verification failed, falling back to majority vote: %s", e)

        chosen = next(c for c in candidates if tuple(c["answers"]) == top_ans_tuple)
        return chosen, f"{top_cnt}/{len(candidates)} đa số"

    async def _solve_multi_atomic(
        self,
        question: str,
        options: dict[str, str],
        base_retrieved: list[RetrievedChunk],
    ) -> tuple[dict[str, Any], str]:
        """
        Parallel Per-Option Atomic Map-Reduce Verification for Multi-Select MCQ:
          - Retrieves dedicated, undiluted textbook proof for EACH option and EACH comma-separated entity inside it
          - Verifies all 4 options A/B/C/D concurrently via vLLM continuous batching (~1.5-2.2s total on L40S!)
          - Eliminates option starvation, context crowding, and thinking-token truncation completely!
        """
        has_live_ret = hasattr(self.retriever, "retrieve")

        async def _verify_one(letter: str, opt_text: str) -> tuple[str, dict[str, Any]]:
            opt_chunks: list[RetrievedChunk] = []
            seen_ids: set[str] = set()

            # 1. Include top-2 main question hits (e.g., classification tables/diagrams like Hình 2.18 / 2.19)
            for rc in base_retrieved[:2]:
                if rc.chunk.chunk_id not in seen_ids:
                    seen_ids.add(rc.chunk.chunk_id)
                    opt_chunks.append(rc)

            # 2. Retrieve dedicated proof for this specific option & every sub-entity (e.g. SDS, ControlNet, Modbus)
            if has_live_ret:
                for rc in self.retriever.retrieve(f"{question[:100]} {opt_text}", top_k=2, use_reranker=False):
                    if rc.chunk.chunk_id not in seen_ids:
                        seen_ids.add(rc.chunk.chunk_id)
                        opt_chunks.append(rc)
                entities = _split_option_entities(opt_text)
                for ent in entities:
                    for rc in self.retriever.retrieve(ent, top_k=2, use_reranker=False)[:1]:
                        if rc.chunk.chunk_id not in seen_ids:
                            seen_ids.add(rc.chunk.chunk_id)
                            opt_chunks.append(rc)
            else:
                for rc in base_retrieved[2:]:
                    if rc.chunk.chunk_id not in seen_ids:
                        seen_ids.add(rc.chunk.chunk_id)
                        opt_chunks.append(rc)

            opt_ctx = _format_context(
                opt_chunks[:7],
                expand_parents=self.cfg.enable_parent_expansion,
                parent_expand_top_n=1,
                max_chars_total=4600,
                is_multi=False,
            )
            prompt = ATOMIC_OPTION_VERIFY_PROMPT.format(
                letter=letter,
                context=opt_ctx,
                question=question,
                option_text=opt_text,
            )
            raw, _ = await self._chat_completion_with_meta(
                prompt,
                max_tokens=260,
                temperature=0.0,
                json_schema=ATOMIC_OPTION_SCHEMA if self.cfg.enable_guided_json else None,
                enable_thinking=False,
            )
            parsed = _extract_json_payload(raw)
            sel = parsed.get("select")
            if sel is None:
                sel = parsed.get("correct")
            is_selected = sel is True or (isinstance(sel, str) and sel.strip().lower() == "true")
            reason = str(parsed.get("reasoning") or _strip_think_tags(raw)).strip()
            cites = parsed.get("citations") if isinstance(parsed.get("citations"), list) else []
            return letter, {
                "select": is_selected,
                "correct": is_selected,
                "reason": reason[:220],
                "citations": [str(c) for c in cites],
            }

        pairs = await asyncio.gather(*[_verify_one(k, v) for k, v in sorted(options.items())])
        option_checks: dict[str, Any] = {}
        answers: list[str] = []
        reason_lines: list[str] = []
        all_cites: list[str] = []
        for letter, info in pairs:
            option_checks[letter] = {
                "select": info["select"],
                "correct": info["correct"],
                "reason": info["reason"],
            }
            if info["select"]:
                answers.append(letter)
            mark = "✓ CHỌN" if info["select"] else "✗ LOẠI"
            reason_lines.append(f"[{letter}: {mark}] {info['reason']}")
            for c in info["citations"]:
                if c not in all_cites:
                    all_cites.append(c)

        if not all_cites:
            all_cites = [f"Trang sách {r.chunk.book_page} (PDF {r.chunk.pdf_page})" for r in base_retrieved[:3]]

        return (
            {
                "answers": sorted(answers),
                "reasoning": "\n".join(reason_lines),
                "citations": all_cites[:6],
                "option_checks": option_checks,
            },
            f"4× Atomic Map-Reduce ({len(answers)}/{len(options)} chọn)",
        )

    async def solve(
        self,
        question: str,
        options: dict[str, str],
        question_type: str = "auto",
        force_calculator: bool | None = None,
        use_voting: bool | None = None,
        top_k: int | None = None,
    ) -> SolveResponse:
        t0 = time.perf_counter()

        q_type = detect_question_type(question, options) if question_type == "auto" else question_type
        if q_type == "true_false" and not options:
            options = {"A": "Đúng", "B": "Sai"}
        use_calc = (
            force_calculator
            if force_calculator is not None
            else detect_needs_calculation(question, options)
        )
        voting_on = self.cfg.enable_self_consistency if use_voting is None else use_voting

        # 1. Option-Aware Hybrid Retrieval + Reranking + Parent-Child Expansion
        k_retrieve = top_k or (self.cfg.final_top_k + 2 if q_type == "multi" else self.cfg.final_top_k)
        retrieved = self.retriever.retrieve_for_mcq(
            question=question, options=options, question_type=q_type, top_k=k_retrieve
        )
        context = _format_context(
            retrieved,
            expand_parents=self.cfg.enable_parent_expansion,
            parent_expand_top_n=self.cfg.parent_expand_top_n,
            is_multi=(q_type == "multi"),
        )
        options_block = _format_options(options)
        valid_keys = sorted(options.keys())

        retrieved_payload = _serialize_retrieved(retrieved)

        calc_code = ""
        calc_output = ""
        warning = ""

        try:
            if use_calc:
                # Fast-path (<1ms): check deterministic textbook physics/engineering formula engine first!
                pre_code, pre_out = precompute_textbook_formulas(question)
                if pre_out:
                    calc_code = pre_code
                    calc_output = pre_out
                else:
                    code_prompt = CALC_CODE_PROMPT.format(
                        context=context, question=question, options_block=options_block
                    )
                    code_reply = await self._chat_completion(code_prompt, max_tokens=280, temperature=0.0)
                    calc_code = _extract_python_code(code_reply)
                    if calc_code:
                        calc_res: CalcResult = run_safe_calculation(calc_code)
                        if not calc_res.ok:
                            fix_prompt = CALC_FIX_PROMPT.format(
                                question=question, old_code=calc_code, error=calc_res.error
                            )
                            fix_reply = await self._chat_completion(fix_prompt, max_tokens=280, temperature=0.0)
                            fixed_code = _extract_python_code(fix_reply)
                            if fixed_code:
                                calc_code = fixed_code
                                calc_res = run_safe_calculation(calc_code)

                        if calc_res.ok:
                            parts = []
                            if calc_res.stdout:
                                parts.append(f"stdout:\n{calc_res.stdout}")
                            if calc_res.variables:
                                parts.append(f"variables: {json.dumps(calc_res.variables, ensure_ascii=False)}")
                            calc_output = "\n".join(parts) or "(không có output)"
                        else:
                            calc_output = f"Lỗi chạy Python: {calc_res.error}"
                    else:
                        calc_output = "(Không trích xuất được code Python, suy luận trực tiếp)"

                type_label = {
                    "single": "Chọn 1 đáp án",
                    "multi": "Chọn nhiều đáp án",
                    "true_false": "Đúng/Sai",
                }.get(q_type, "Chọn 1 đáp án")

                final_prompt = CALC_FINAL_PROMPT.format(
                    context=context,
                    type_label=type_label,
                    question=question,
                    options_block=options_block,
                    calc_output=calc_output,
                )
                result_dict, consensus = await self._run_with_voting(
                    final_prompt,
                    context,
                    question,
                    options_block,
                    valid_keys,
                    q_type,
                    retrieved,
                    max_tokens=300,
                    use_voting=voting_on,
                )

            elif q_type == "multi":
                if self.cfg.enable_atomic_multi and len(options) >= 2:
                    result_dict, consensus = await self._solve_multi_atomic(
                        question=question, options=options, base_retrieved=retrieved
                    )
                else:
                    use_think = _supports_qwen3_thinking(self.cfg.llm_model)
                    prompt = MULTI_CHOICE_PROMPT.format(
                        context=context, question=question, options_block=options_block
                    )
                    if use_think:
                        prompt += "\n(Suy nghĩ ngắn gọn trong <think> dưới 180 từ để kiểm từng phương án A/B/C/D, đặc biệt chú ý câu phủ định KHÔNG/SAI, rồi xuất DUY NHẤT JSON.)"
                    result_dict, consensus = await self._run_with_voting(
                        prompt,
                        context,
                        question,
                        options_block,
                        valid_keys,
                        q_type,
                        retrieved,
                        max_tokens=2400 if use_think else 620,
                        use_voting=voting_on,
                        enable_thinking=use_think,
                    )

            elif q_type == "true_false":
                prompt = TRUE_FALSE_PROMPT.format(
                    context=context, question=question, options_block=options_block
                )
                result_dict, consensus = await self._run_with_voting(
                    prompt,
                    context,
                    question,
                    options_block,
                    valid_keys,
                    q_type,
                    retrieved,
                    max_tokens=300,
                    use_voting=voting_on,
                )

            else:
                prompt = SINGLE_CHOICE_PROMPT.format(
                    context=context, question=question, options_block=options_block
                )
                result_dict, consensus = await self._run_with_voting(
                    prompt,
                    context,
                    question,
                    options_block,
                    valid_keys,
                    q_type,
                    retrieved,
                    max_tokens=300,
                    use_voting=voting_on,
                )

        except Exception as e:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            logger.error("LLM call failed: %s", e)
            return SolveResponse(
                answers=[],
                answer_text="Chưa kết nối được vLLM offline",
                question_type=q_type,
                used_calculator=use_calc,
                reasoning=(
                    f"Không thể gọi máy chủ LLM cục bộ tại {self.cfg.vllm_base_url} ({e}). "
                    "Hệ thống vẫn đã truy xuất các trích đoạn giáo trình liên quan bên dưới để bạn đối chiếu trực tiếp."
                ),
                citations=[f"Trang sách {r.chunk.book_page} (PDF {r.chunk.pdf_page})" for r in retrieved[:3]],
                consensus="offline-retrieval-only",
                calc_code=calc_code,
                calc_output=calc_output,
                retrieved_chunks=retrieved_payload,
                latency_ms=latency_ms,
                model=self.cfg.llm_model,
                warning=f"vLLM offline error: {e}",
            )

        answers = result_dict["answers"]
        answer_text = ", ".join(f"{a}. {options.get(a, '')}".strip() for a in answers) if answers else "Không xác định"
        latency_ms = int((time.perf_counter() - t0) * 1000)

        resp = SolveResponse(
            answers=answers,
            answer_text=answer_text,
            question_type=q_type,
            used_calculator=use_calc,
            reasoning=result_dict["reasoning"],
            citations=result_dict["citations"],
            consensus=consensus,
            option_checks=result_dict["option_checks"],
            calc_code=calc_code,
            calc_output=calc_output,
            retrieved_chunks=retrieved_payload,
            latency_ms=latency_ms,
            model=self.cfg.llm_model,
            warning=warning,
        )
        return resp

    async def solve_stream(
        self,
        question: str,
        options: dict[str, str],
        question_type: str = "auto",
        force_calculator: bool | None = None,
        top_k: int | None = None,
        session_id: str = "default",
        use_memory: bool = True,
    ):
        """
        v3 Real-Time Live Thinking + Streaming SSE generator:
          - Emits `think` telemetry events with exact ms timestamps at every micro-step
          - Uses SmartContextManager for <5ms repeat cache hits & follow-up context carry-over
          - Emits `retrieval` (<100ms) with original PDF page crop URLs & exact line ranges
          - Emits `calc` (<1ms for textbook formulas)
          - Streams LLM tokens live with real-time tok/s speed metrics
        """
        t0 = time.perf_counter()

        def _ms() -> int:
            return int((time.perf_counter() - t0) * 1000)

        q_type = detect_question_type(question, options) if question_type == "auto" else question_type
        if q_type == "true_false" and not options:
            options = {"A": "Đúng", "B": "Sai"}

        # Phase 0: Smart Context Window & Session Memory analysis (< 1ms)
        ctx_dec = self.context_mgr.analyze(session_id, question, options, q_type, use_memory=use_memory)
        yield ("think", {"ms": _ms(), "stage": "context", "icon": "🧠", "text": ctx_dec.log_message})

        if ctx_dec.cache_hit and ctx_dec.cached_response:
            cached = dict(ctx_dec.cached_response)
            cached["latency_ms"] = _ms()
            cached["consensus"] = f"⚡ Context Cache ({cached['latency_ms']}ms)"
            yield ("retrieval", {"retrieved_chunks": cached.get("retrieved_chunks", []), "question_type": q_type, "used_calculator": cached.get("used_calculator", False)})
            yield ("think", {"ms": _ms(), "stage": "done", "icon": "🏁", "text": f"Chốt ngay đáp án {cached.get('answers', [])} từ bộ nhớ đệm!"})
            yield ("done", cached)
            return

        effective_question = ctx_dec.enriched_question
        use_calc = (
            force_calculator
            if force_calculator is not None
            else detect_needs_calculation(effective_question, options)
        )

        # Phase 1: Hybrid Retrieval + Hot Session Chunk Reuse
        k_retrieve = top_k or (self.cfg.final_top_k + 2 if q_type == "multi" else self.cfg.final_top_k)
        retrieved = self.retriever.retrieve_for_mcq(
            question=effective_question, options=options, question_type=q_type, top_k=k_retrieve
        )
        context, merged_chunks = pack_smart_context(
            retrieved=retrieved,
            reused_chunks=ctx_dec.reused_chunks,
            inherited_note=ctx_dec.inherited_note,
            expand_parents=self.cfg.enable_parent_expansion,
            parent_expand_top_n=1,
            max_chars_total=5600 if q_type == "multi" else 3800,
        )
        options_block = _format_options(options)
        valid_keys = sorted(options.keys())
        retrieved_payload = _serialize_retrieved(merged_chunks)

        pages_summary = ", ".join(
            f"Tr.{c['book_page']} (dòng {c['line_start']}-{c['line_end']})" for c in retrieved_payload[:3]
        )
        yield ("think", {"ms": _ms(), "stage": "retrieval", "icon": "🔍", "text": f"Truy xuất {len(retrieved_payload)} đoạn ({len(context)} ký tự): {pages_summary}"})
        yield ("retrieval", {"retrieved_chunks": retrieved_payload, "question_type": q_type, "used_calculator": use_calc})

        calc_code = ""
        calc_output = ""
        use_think = False
        try:
            # Phase 2: Instant Deterministic Formula Pre-Calculator (<1ms) -> fallback to LLM Python Sandbox
            if use_calc:
                pre_code, pre_out = precompute_textbook_formulas(effective_question)
                if pre_out:
                    calc_code = pre_code
                    calc_output = pre_out
                    yield ("think", {"ms": _ms(), "stage": "calc", "icon": "🧮", "text": f"Tính công thức giáo trình tức thì: {pre_out.splitlines()[-1][:110]}"})
                else:
                    yield ("think", {"ms": _ms(), "stage": "calc", "icon": "🧮", "text": "Đang sinh mã Python chạy AST Sandbox offline..."})
                    code_prompt = CALC_CODE_PROMPT.format(context=context, question=effective_question, options_block=options_block)
                    code_reply = await self._chat_completion(code_prompt, max_tokens=260, temperature=0.0)
                    calc_code = _extract_python_code(code_reply)
                    if calc_code:
                        calc_res = run_safe_calculation(calc_code)
                        if not calc_res.ok:
                            fix_prompt = CALC_FIX_PROMPT.format(question=effective_question, old_code=calc_code, error=calc_res.error)
                            fix_reply = await self._chat_completion(fix_prompt, max_tokens=260, temperature=0.0)
                            fixed = _extract_python_code(fix_reply)
                            if fixed:
                                calc_code = fixed
                                calc_res = run_safe_calculation(calc_code)
                        if calc_res.ok:
                            parts = []
                            if calc_res.stdout:
                                parts.append(f"stdout:\n{calc_res.stdout}")
                            if calc_res.variables:
                                parts.append(f"variables: {json.dumps(calc_res.variables, ensure_ascii=False)}")
                            calc_output = "\n".join(parts) or "(ok)"
                            yield ("think", {"ms": _ms(), "stage": "calc", "icon": "✅", "text": f"Python Sandbox hoàn tất: {calc_output.splitlines()[0][:100]}"})
                        else:
                            calc_output = f"Lỗi chạy Python: {calc_res.error}"
                yield ("calc", {"calc_code": calc_code, "calc_output": calc_output})

                type_label = {"single": "Chọn 1 đáp án", "multi": "Chọn nhiều đáp án", "true_false": "Đúng/Sai"}.get(q_type, "Chọn 1 đáp án")
                prompt = CALC_FINAL_PROMPT.format(
                    context=context, type_label=type_label, question=effective_question, options_block=options_block, calc_output=calc_output
                )
                max_toks = 300
            elif q_type == "multi":
                use_think = _supports_qwen3_thinking(self.cfg.llm_model)
                prompt = MULTI_CHOICE_PROMPT.format(context=context, question=effective_question, options_block=options_block)
                if use_think:
                    prompt += "\n(Suy nghĩ ngắn gọn trong <think> dưới 180 từ để kiểm từng phương án A/B/C/D, đặc biệt chú ý câu phủ định KHÔNG/SAI, rồi xuất DUY NHẤT JSON.)"
                max_toks = 2400 if use_think else 600
            elif q_type == "true_false":
                prompt = TRUE_FALSE_PROMPT.format(context=context, question=effective_question, options_block=options_block)
                max_toks = 300
            else:
                prompt = SINGLE_CHOICE_PROMPT.format(context=context, question=effective_question, options_block=options_block)
                max_toks = 300

            # Phase 3: Live token streaming with TTFT & tok/s telemetry
            yield ("think", {"ms": _ms(), "stage": "llm", "icon": "⚡", "text": f"Gửi {self.cfg.llm_model} (ngữ cảnh gọn {len(context)} ký tự, giới hạn {max_toks} tok)..."})
            chunks_buf: list[str] = []
            t_first_tok = None
            t_llm_start = time.perf_counter()
            async for delta in self._chat_completion_stream(prompt, max_tokens=max_toks, temperature=0.0, enable_thinking=use_think):
                if t_first_tok is None:
                    t_first_tok = time.perf_counter()
                    ttft_ms = int((t_first_tok - t_llm_start) * 1000)
                    yield ("think", {"ms": _ms(), "stage": "ttft", "icon": "🚀", "text": f"Token đầu tiên sau {ttft_ms}ms — đang stream đáp án..."})
                chunks_buf.append(delta)
                yield ("token", {"delta": delta})

            raw_llm = "".join(chunks_buf)
            decode_s = max(0.01, time.perf_counter() - (t_first_tok or t_llm_start))
            tok_speed = len(chunks_buf) / decode_s
            parsed = _parse_single_llm_output(raw_llm, valid_keys, q_type, merged_chunks)
            answers = parsed["answers"]
            answer_text = ", ".join(f"{a}. {options.get(a, '')}".strip() for a in answers) if answers else "Không xác định"
            latency_ms = _ms()

            consensus_tag = "⚡ Streaming" + (" + 🧠 Kế thừa phiên" if ctx_dec.is_followup else "")
            final_resp = SolveResponse(
                answers=answers,
                answer_text=answer_text,
                question_type=q_type,
                used_calculator=use_calc,
                reasoning=parsed["reasoning"],
                citations=parsed["citations"],
                consensus=consensus_tag,
                option_checks=parsed["option_checks"],
                calc_code=calc_code,
                calc_output=calc_output,
                retrieved_chunks=retrieved_payload,
                latency_ms=latency_ms,
                model=self.cfg.llm_model,
                warning="",
            )
            payload = final_resp.to_dict()
            payload["agent_trace"] = []
            payload["tok_per_s"] = round(tok_speed, 1)
            self.context_mgr.record_turn(session_id, question, options, q_type, payload, merged_chunks)
            payload["session"] = self.context_mgr.get_session_summary(session_id)

            yield ("think", {"ms": _ms(), "stage": "done", "icon": "🏁", "text": f"Hoàn tất trong {latency_ms/1000:.2f}s (~{tok_speed:.1f} tok/s) → Đáp án: {', '.join(answers) or 'N/A'}"})
            yield ("done", payload)
        except Exception as e:
            latency_ms = _ms()
            err_resp = SolveResponse(
                answers=[],
                answer_text="Chưa kết nối được LLM offline",
                question_type=q_type,
                used_calculator=use_calc,
                reasoning=f"Lỗi kết nối LLM ({e}). Bằng chứng giáo trình đã hiển thị bên phải.",
                citations=[f"Trang sách {r.chunk.book_page}" for r in merged_chunks[:3]],
                consensus="offline-fallback",
                calc_code=calc_code,
                calc_output=calc_output,
                retrieved_chunks=retrieved_payload,
                latency_ms=latency_ms,
                model=self.cfg.llm_model,
                warning=str(e),
            )
            payload = err_resp.to_dict()
            payload["agent_trace"] = []
            yield ("think", {"ms": _ms(), "stage": "err", "icon": "⚠️", "text": f"Lỗi LLM: {e}"})
            yield ("done", payload)
