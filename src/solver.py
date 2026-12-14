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
from .prompts import (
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


def detect_question_type(raw_text: str, options: dict[str, str]) -> str:
    folded = strip_accents(raw_text).lower()
    if re.search(r"\(\s*dung\s*/\s*sai\s*\)", folded) or "dung/sai" in folded:
        return "true_false"
    if re.search(r"\(\s*chon\s+nhieu\s+dap\s+an\s*\)", folded) or "nhieu dap an" in folded:
        return "multi"
    if re.search(r"\(\s*chon\s+1\s+dap\s+an\s*\)", folded) or "chon mot dap an" in folded:
        return "single"

    opt_vals = [strip_accents(v).strip().lower() for v in options.values() if v.strip()]
    if len(opt_vals) == 2 and set(opt_vals) <= {"dung", "sai", "true", "false"}:
        return "true_false"

    if re.search(r"\b(nhung\s+.{1,40}\s+nao\s+sau\s+day|cac\s+.{1,40}\s+nao\s+sau\s+day)\b", folded):
        return "multi"
    return "single"


def detect_needs_calculation(question: str, options: dict[str, str]) -> bool:
    full = question + " " + " ".join(options.values())
    folded = strip_accents(full).lower()
    nums_in_q = re.findall(r"(?<![A-Za-z\-])\d+(?:[.,]\d+)?(?![A-Za-z])", question)
    unit_hits = len(UNIT_NUMBER_RE.findall(full))
    kw_hits = sum(1 for kw in CALC_KEYWORDS_FOLDED if kw in folded)

    if unit_hits >= 2:
        return True
    if len(nums_in_q) >= 1 and unit_hits >= 1:
        return True
    if len(nums_in_q) >= 2 and kw_hits >= 1:
        return True
    if "ty so" in folded and len(nums_in_q) >= 1:
        return True
    return False


def parse_raw_question(raw_text: str, override_type: str = "auto") -> ParsedQuestion:
    text = raw_text.strip()
    text_norm = re.sub(r"[ \t]{2,}([A-Da-d][\.\)])\s+", r"\n\1 ", text)
    text_norm = re.sub(r"\s+([B-Db-d][\.\)])\s+(?=[ĐđSsA-Z0-9])", r"\n\1 ", text_norm)

    lines = [ln.strip() for ln in text_norm.splitlines() if ln.strip()]
    stem_lines: list[str] = []
    options: dict[str, str] = {}
    current_opt: str | None = None

    opt_re = re.compile(r"^([A-Da-d])[\.\)]\s*(.+)$")
    for ln in lines:
        m = opt_re.match(ln)
        if m:
            letter = m.group(1).upper()
            val = m.group(2).strip()
            inline_next = re.split(r"\s{2,}([B-Db-d])[\.\)]\s*", val)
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

    clean_stem = re.sub(
        r"^(?:Câu|Cau)\s*\d+\s*[:.]?\s*(?:\([^)]{1,35}\))?\s*", "", stem, flags=re.IGNORECASE
    ).strip()
    if not clean_stem:
        clean_stem = stem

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


def _extract_json_payload(text: str) -> dict[str, Any]:
    cleaned = _strip_think_tags(text)
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    for blk in reversed(blocks):
        try:
            return json.loads(blk.strip())
        except json.JSONDecodeError:
            pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            pass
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
            if isinstance(v, dict) and v.get("correct") is True and k.upper() in valid_set
        ]
        if checked:
            ans = checked

    dedup = sorted(set(a for a in ans if a in valid_set))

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
    parent_expand_top_n: int = 4,
    max_chars_total: int = 12500,
) -> str:
    """
    Build rich context using Parent-Child expansion:
      - Top-N hits expand to their full deduplicated parent page (preserving full tables & derivations)
      - Remaining hits include focused child chunks (skipping pages already included via parent)
    """
    parts: list[str] = []
    seen_pages: set[int] = set()
    total = 0
    expanded_cnt = 0

    for i, rc in enumerate(chunks, start=1):
        pdf_p = rc.chunk.pdf_page
        if expand_parents and expanded_cnt < parent_expand_top_n and rc.parent_text:
            if pdf_p > 0 and pdf_p in seen_pages:
                continue
            body = rc.parent_text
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
        if total + len(block) > max_chars_total and parts:
            # Try adding child snippet instead of full parent if parent was too big
            if tag == "Toàn trang gốc":
                block = f"--- Trích đoạn #{i} {rc.chunk.context_header} ---\n{rc.chunk.text}"
            if total + len(block) > max_chars_total:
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


class OfflineRAGSolver:
    """v2 Complete offline RAG + <=7B LLM solver with Self-Consistency Voting & Self-Correcting Calculator."""

    def __init__(self, retriever: HybridRetriever, cfg: Settings = settings):
        self.retriever = retriever
        self.cfg = cfg

    async def _chat_completion(
        self,
        user_prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        url = f"{self.cfg.vllm_base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": self.cfg.llm_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.cfg.llm_temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.cfg.llm_max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self.cfg.vllm_api_key}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=self.cfg.llm_timeout_sec) as client:
            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]

    async def check_llm_health(self) -> dict[str, Any]:
        url = f"{self.cfg.vllm_base_url.rstrip('/')}/models"
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                resp = await client.get(url)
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
    ) -> tuple[dict[str, Any], str]:
        """Run 1 pass (fast mode) or N=3 parallel Self-Consistency passes + Disagreement Judge."""
        n_samples = self.cfg.consistency_samples if use_voting else 1
        if n_samples <= 1:
            raw = await self._chat_completion(prompt, max_tokens=max_tokens, temperature=0.0)
            return _parse_single_llm_output(raw, valid_keys, question_type, retrieved), "1/1"

        # vLLM continuous batching runs these concurrently at nearly single-call latency on L40S
        temps = [0.0] + [0.28] * (n_samples - 1)
        raw_replies = await asyncio.gather(
            *[self._chat_completion(prompt, max_tokens=max_tokens, temperature=t) for t in temps]
        )
        candidates = [_parse_single_llm_output(r, valid_keys, question_type, retrieved) for r in raw_replies]
        vote_keys = [tuple(c["answers"]) for c in candidates if c["answers"]]

        if not vote_keys:
            return candidates[0], f"0/{n_samples}"

        counts = Counter(vote_keys)
        top_ans_tuple, top_cnt = counts.most_common(1)[0]

        # Unanimous consensus -> immediate high-confidence return
        if top_cnt == n_samples:
            chosen = next(c for c in candidates if tuple(c["answers"]) == top_ans_tuple)
            return chosen, f"{top_cnt}/{n_samples} đồng thuận"

        # Disagreement -> run fast 1-shot Judge/Verifier pass comparing competing paths against textbook
        type_label = {
            "single": "Chọn 1 đáp án",
            "multi": "Chọn nhiều đáp án",
            "true_false": "Đúng/Sai",
        }.get(question_type, "Chọn 1 đáp án")

        cand_lines = []
        for idx, c in enumerate(candidates, start=1):
            cand_lines.append(f"Luồng {idx}: Đáp án = {c['answers']}\nLập luận: {c['reasoning'][:450]}")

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
                # Preserve option_checks from matching candidate for UI table if multi-choice
                if question_type == "multi" and not judged["option_checks"]:
                    for c in candidates:
                        if c["answers"] == judged["answers"] and c["option_checks"]:
                            judged["option_checks"] = c["option_checks"]
                            break
                return judged, f"{top_cnt}/{n_samples} → Judge xác minh"
        except Exception as e:
            logger.warning("Judge verification failed, falling back to majority vote: %s", e)

        chosen = next(c for c in candidates if tuple(c["answers"]) == top_ans_tuple)
        return chosen, f"{top_cnt}/{n_samples} đa số"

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
        )
        options_block = _format_options(options)
        valid_keys = sorted(options.keys())

        retrieved_payload = [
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
            for r in retrieved
        ]

        calc_code = ""
        calc_output = ""
        warning = ""

        try:
            if use_calc:
                code_prompt = CALC_CODE_PROMPT.format(
                    context=context, question=question, options_block=options_block
                )
                code_reply = await self._chat_completion(code_prompt, max_tokens=650, temperature=0.0)
                calc_code = _extract_python_code(code_reply)
                if calc_code:
                    calc_res: CalcResult = run_safe_calculation(calc_code)
                    # Self-correction retry if Python calculation failed
                    if not calc_res.ok:
                        fix_prompt = CALC_FIX_PROMPT.format(
                            question=question, old_code=calc_code, error=calc_res.error
                        )
                        fix_reply = await self._chat_completion(fix_prompt, max_tokens=650, temperature=0.0)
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
                    code=calc_code or "# none",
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
                    max_tokens=self.cfg.llm_max_tokens,
                    use_voting=voting_on,
                )

            elif q_type == "multi":
                prompt = MULTI_CHOICE_PROMPT.format(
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
                    max_tokens=1300,
                    use_voting=voting_on,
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
                    max_tokens=self.cfg.llm_max_tokens,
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
                    max_tokens=self.cfg.llm_max_tokens,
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

        return SolveResponse(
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
