"""
Principled Offline Tool-Calling RAG Agent for AI4Industry Challenge 2026.

Architectural Principles Implemented:
  1. Pre-Seeded Evidence: Runs Hybrid Retrieval at Step 0 so simple factual questions finish in 1 LLM call.
  2. Bounded Plan-Act-Observe-Reflect Loop: Max 5 steps + hard 55s time budget (safe inside 90s match limit).
  3. Tool-First Verification Guardrail: Enforces `python_calculator` on numerical questions before accepting
     `submit_final_answer`; encourages `lookup_table_or_formula`, `read_full_page`, and `verify_option`
     whenever evidence is incomplete.
  4. Native OpenAI Tool Calling + Universal Text-JSON Fallback: Works seamlessly on vLLM (Qwen2.5/Qwen3
     with `--enable-auto-tool-choice`) AND on any OpenAI-compatible local backend without native tool parsing.
  5. Full Observability: Emits a clean structured `agent_trace` of every tool call & latency for the UI.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import asdict
from typing import Any

import httpx

from .config import Settings, settings
from .retriever import HybridRetriever
from .solver import (
    SolveResponse,
    _extract_json_payload,
    _format_context,
    _format_options,
    _normalize_answers,
    _serialize_retrieved,
    _strip_think_tags,
    detect_needs_calculation,
    detect_question_type,
)
from .tools import TOOLS_SCHEMA, OfflineToolRegistry, ToolStep

logger = logging.getLogger(__name__)

AGENT_SYSTEM_PROMPT = """Bạn là **Technical RAG Agent** chuyên gia về *Mạng truyền thông công nghiệp* (Giáo trình GS. Hoàng Minh Sơn, 2006).
Bạn làm việc hoàn toàn OFFLINE theo chu trình **Suy luận → Gọi công cụ → Quan sát → Kiểm chứng → Chốt đáp án**.

### Các công cụ khả dụng:
- `search_textbook(query, top_k)`: Tìm thêm trích đoạn khi bằng chứng ban đầu chưa đủ.
- `read_full_page(page)`: Đọc toàn bộ 1 trang sách (rất hữu ích khi bảng hoặc công thức bị cắt giữa chừng).
- `lookup_table_or_formula(topic)`: Tra chuyên biệt các bảng thông số kỹ thuật (Bảng 2.1–5.2) và công thức LaTeX.
- `verify_option(option_letter, option_text, question_context)`: Kiểm chứng riêng 1 phương án A/B/C/D (đặc biệt hiệu quả cho câu Chọn nhiều đáp án và Đúng/Sai).
- `python_calculator(code)`: Chạy mã Python (`math`) tính chính xác phép tính số học/đơn vị (BẮT BUỘC cho câu tính toán!).
- `submit_final_answer(answers, reasoning, citations, option_checks)`: Chốt đáp án cuối cùng sau khi đã đủ căn cứ.

### Nguyên tắc hành động:
1. Đọc kỹ bằng chứng truy xuất sẵn ở đầu hội thoại. Nếu đã có đầy đủ căn cứ rõ ràng (không cần tính toán, không thiếu bảng/phương án), hãy gọi ngay `submit_final_answer` để tối ưu tốc độ!
2. Nếu câu hỏi yêu cầu tính toán số học/đơn vị/tỷ số → **BẮT BUỘC** gọi `python_calculator` trước, đối chiếu kết quả số rồi mới gọi `submit_final_answer`.
3. Nếu trích đoạn nhắc tới một bảng (`Bảng 3.1`, `Bảng 4.9`...) mà chưa thấy đủ dòng bảng → gọi `lookup_table_or_formula` hoặc `read_full_page`.
4. Nếu câu hỏi là **Chọn nhiều đáp án** và có phương án chưa chắc chắn → gọi `verify_option` cho phương án đó, sau đó điền đầy đủ `option_checks` cho cả A, B, C, D khi gọi `submit_final_answer`.
5. Nếu câu hỏi là **Đúng/Sai** → kiểm tra kỹ từng chi tiết dễ gài bẫy ("chủ yếu", "chỉ", "luôn", "tất cả") so với câu chữ gốc trong sách.
6. Không bao giờ gọi tool thừa lặp lại cùng một truy vấn. Khi gọi `submit_final_answer`, chỉ chọn đáp án có căn cứ trực tiếp từ sách."""


def _parse_text_tool_call(content: str) -> tuple[str, dict[str, Any]] | None:
    """Fallback parser if an LLM emits JSON tool call in plain content instead of native tool_calls."""
    cleaned = _strip_think_tags(content)
    # Match <tool_call>{"name": ..., "arguments": ...}</tool_call> (Hermes / Qwen native tag style)
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", cleaned, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(1))
            if "name" in obj:
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                return str(obj["name"]), args if isinstance(args, dict) else {}
        except Exception:
            pass

    payload = _extract_json_payload(cleaned)
    if isinstance(payload, dict):
        if "tool" in payload and isinstance(payload.get("arguments"), dict):
            return str(payload["tool"]), payload["arguments"]
        if "name" in payload and isinstance(payload.get("arguments"), dict):
            return str(payload["name"]), payload["arguments"]
        if "answers" in payload:
            return "submit_final_answer", payload
    return None


class TechnicalRAGAgent:
    """Principled ReAct Tool-Calling Agent over the 271-page Industrial Networking Knowledge Base."""

    def __init__(self, retriever: HybridRetriever, cfg: Settings = settings):
        self.retriever = retriever
        self.cfg = cfg
        self.tools = OfflineToolRegistry(retriever)
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self.cfg.llm_timeout_sec,
                limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
            )
        return self._client

    def refresh_tools(self) -> None:
        self.tools = OfflineToolRegistry(self.retriever)

    async def _llm_step(
        self,
        messages: list[dict[str, Any]],
        use_native_tools: bool = True,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        url = f"{self.cfg.vllm_base_url.rstrip('/')}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.cfg.llm_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": self.cfg.llm_max_tokens,
        }
        if use_native_tools:
            payload["tools"] = TOOLS_SCHEMA
            payload["tool_choice"] = "auto"

        headers = {
            "Authorization": f"Bearer {self.cfg.vllm_api_key}",
            "Content-Type": "application/json",
        }
        client = self._get_client()
        resp = await client.post(url, json=payload, headers=headers)
        # Graceful fallback if backend doesn't support `tools` parameter (e.g. older server/model)
        if resp.status_code in (400, 422) and use_native_tools:
            logger.info("Native tools rejected (%s); retrying in structured JSON ReAct mode.", resp.status_code)
            payload.pop("tools", None)
            payload.pop("tool_choice", None)
            # Append concise JSON tool-call format reminder
            msgs_fb = list(messages)
            msgs_fb[-1] = {
                "role": msgs_fb[-1]["role"],
                "content": msgs_fb[-1]["content"]
                + '\n\n(Trả về DUY NHẤT một khối JSON: hoặc `{"tool": "<tên_tool>", "arguments": {...}}` để gọi công cụ, '
                'hoặc `{"answers": ["A"], "reasoning": "...", "citations": ["Trang ..."], "option_checks": {...}}` để chốt đáp án.)',
            }
            payload["messages"] = msgs_fb
            resp = await client.post(url, json=payload, headers=headers)

        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]

    async def solve(
        self,
        question: str,
        options: dict[str, str],
        question_type: str = "auto",
        force_calculator: bool | None = None,
        max_steps: int = 5,
        time_budget_sec: float = 55.0,
        top_k: int | None = None,
    ) -> tuple[SolveResponse, list[dict[str, Any]]]:
        """
        Run the bounded ReAct Tool-Calling Agent and return (SolveResponse, agent_trace).
        """
        t0 = time.perf_counter()
        trace: list[ToolStep] = []

        q_type = detect_question_type(question, options) if question_type == "auto" else question_type
        if q_type == "true_false" and not options:
            options = {"A": "Đúng", "B": "Sai"}
        needs_calc = (
            force_calculator
            if force_calculator is not None
            else detect_needs_calculation(question, options)
        )
        valid_keys = sorted(options.keys()) or ["A", "B", "C", "D"]

        # Step 0: Pre-seeded Hybrid Retrieval (saves 1 LLM round-trip!)
        t_ret = time.perf_counter()
        k_init = top_k or (self.cfg.final_top_k + 1 if q_type == "multi" else self.cfg.final_top_k)
        retrieved = self.retriever.retrieve_for_mcq(
            question=question, options=options, question_type=q_type, top_k=k_init
        )
        ret_ms = int((time.perf_counter() - t_ret) * 1000)
        pages_preview = ", ".join(f"Tr.{r.chunk.book_page}" for r in retrieved[:4])
        trace.append(
            ToolStep(
                step=0,
                tool="search_textbook (pre-seed)",
                arguments={"query": question[:100], "top_k": k_init},
                summary=f"Truy xuất sẵn {len(retrieved)} đoạn ({pages_preview})",
                latency_ms=ret_ms,
                ok=True,
            )
        )

        context = _format_context(
            retrieved,
            expand_parents=self.cfg.enable_parent_expansion,
            parent_expand_top_n=self.cfg.parent_expand_top_n,
        )
        options_block = _format_options(options)

        retrieved_payload = _serialize_retrieved(retrieved)

        type_label = {
            "single": "Chọn 1 đáp án đúng nhất",
            "multi": "Chọn NHIỀU đáp án đúng (kiểm chứng độc lập A, B, C, D)",
            "true_false": "Đúng / Sai (kiểm tra kỹ từng vế dễ gài bẫy)",
        }.get(q_type, "Chọn 1 đáp án")

        directives = []
        if needs_calc:
            directives.append("⚠️ ĐÂY LÀ CÂU TÍNH TOÁN: BẮT BUỘC gọi `python_calculator` trước khi gọi `submit_final_answer`!")
        if q_type == "multi":
            directives.append("⚠️ ĐÂY LÀ CÂU CHỌN NHIỀU ĐÁP ÁN: Đánh giá độc lập A, B, C, D (gọi `verify_option` nếu còn nghi ngờ) và điền đủ `option_checks`.")
        directive_str = ("\n" + "\n".join(directives)) if directives else ""

        user_brief = (
            f"=== CÂU HỎI ({type_label}) ===\n{question}\n\n"
            f"=== CÁC PHƯƠNG ÁN ===\n{options_block}{directive_str}\n\n"
            f"=== BẰNG CHỨNG TRUY XUẤT BAN ĐẦU (Bước 0) ===\n{context}\n\n"
            "Hãy phân tích và gọi công cụ cần thiết (hoặc gọi `submit_final_answer` ngay nếu đã đủ căn cứ chắc chắn)."
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_brief},
        ]

        calc_used = False
        last_calc_code = ""
        last_calc_out = ""
        final_payload: dict[str, Any] | None = None
        last_raw_text = ""
        warning = ""
        use_native_tools = True

        try:
            for step_idx in range(1, max_steps + 1):
                if time.perf_counter() - t0 > time_budget_sec:
                    warning = "Đạt ngưỡng thời gian Agent, tự động chốt đáp án tốt nhất."
                    break

                # On final step, explicitly instruct to submit final answer now
                if step_idx == max_steps:
                    messages.append(
                        {
                            "role": "user",
                            "content": "Đây là bước cuối cùng. Hãy gọi ngay `submit_final_answer` với đáp án chính xác nhất dựa trên toàn bộ thông tin đã thu thập.",
                        }
                    )

                t_llm = time.perf_counter()
                msg = await self._llm_step(messages, use_native_tools=use_native_tools, temperature=0.0)
                llm_ms = int((time.perf_counter() - t_llm) * 1000)

                content = msg.get("content") or ""
                last_raw_text = content
                tool_calls = msg.get("tool_calls") or []

                # Normalize tool calls (native OpenAI list OR text-JSON fallback)
                parsed_calls: list[tuple[str, str, dict[str, Any]]] = []
                if tool_calls:
                    for tc in tool_calls:
                        tc_id = tc.get("id") or f"call_{step_idx}"
                        fn = tc.get("function") or {}
                        fn_name = str(fn.get("name", ""))
                        raw_args = fn.get("arguments", {})
                        if isinstance(raw_args, str):
                            try:
                                args_dict = json.loads(raw_args)
                            except json.JSONDecodeError:
                                args_dict = {}
                        elif isinstance(raw_args, dict):
                            args_dict = raw_args
                        else:
                            args_dict = {}
                        parsed_calls.append((tc_id, fn_name, args_dict))
                else:
                    fb = _parse_text_tool_call(content)
                    if fb:
                        parsed_calls.append((f"call_fb_{step_idx}", fb[0], fb[1]))
                    else:
                        # No tool call and no JSON -> treat plain text as final reasoning fallback
                        final_payload = {"answers": [], "reasoning": _strip_think_tags(content)}
                        trace.append(
                            ToolStep(
                                step=step_idx,
                                tool="direct_response",
                                arguments={},
                                summary="Mô hình trả lời trực tiếp",
                                latency_ms=llm_ms,
                                ok=True,
                            )
                        )
                        break

                # Append assistant message to conversation history
                if tool_calls:
                    messages.append({"role": "assistant", "content": content, "tool_calls": tool_calls})
                else:
                    messages.append({"role": "assistant", "content": content})

                # Check for terminal submit_final_answer
                submitted = [c for c in parsed_calls if c[1] == "submit_final_answer"]
                if submitted:
                    tc_id, _, sub_args = submitted[0]
                    # Guardrail: Enforce Python calculator on numerical questions if not yet executed
                    if needs_calc and not calc_used and step_idx < max_steps - 1:
                        bounce = (
                            "KIỂM CHỨNG: Đây là câu hỏi tính toán nhưng bạn chưa gọi `python_calculator`. "
                            "Hãy gọi `python_calculator` để tính toán chính xác bằng Python trước khi chốt đáp án!"
                        )
                        trace.append(
                            ToolStep(
                                step=step_idx,
                                tool="guardrail_check",
                                arguments={"reason": "missing_python_calculator"},
                                summary="Yêu cầu Agent chạy Python Calculator trước khi chốt",
                                latency_ms=llm_ms,
                                ok=False,
                            )
                        )
                        if tool_calls:
                            messages.append({"role": "tool", "tool_call_id": tc_id, "content": bounce})
                        else:
                            messages.append({"role": "user", "content": bounce})
                        continue

                    final_payload = sub_args
                    trace.append(
                        ToolStep(
                            step=step_idx,
                            tool="submit_final_answer",
                            arguments={"answers": sub_args.get("answers", [])},
                            summary=f"Chốt đáp án: {sub_args.get('answers', [])}",
                            latency_ms=llm_ms,
                            ok=True,
                        )
                    )
                    break

                # Execute all non-terminal tool calls in parallel
                async def _run_one(tc_id: str, fn_name: str, args_dict: dict[str, Any]):
                    t_tool = time.perf_counter()
                    obs, summary, ok = await asyncio.to_thread(self.tools.execute, fn_name, args_dict)
                    ms = int((time.perf_counter() - t_tool) * 1000)
                    return tc_id, fn_name, args_dict, obs, summary, ok, ms

                tool_results = await asyncio.gather(
                    *[_run_one(tc_id, fn_name, args_dict) for tc_id, fn_name, args_dict in parsed_calls]
                )

                for tc_id, fn_name, args_dict, obs, summary, ok, ms in tool_results:
                    if fn_name == "python_calculator":
                        calc_used = True
                        last_calc_code = str(args_dict.get("code", ""))
                        last_calc_out = obs
                    trace.append(
                        ToolStep(
                            step=step_idx,
                            tool=fn_name,
                            arguments=args_dict,
                            summary=summary,
                            latency_ms=ms + llm_ms,
                            ok=ok,
                        )
                    )
                    if tool_calls:
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": obs})
                    else:
                        messages.append({"role": "user", "content": f"Kết quả từ `{fn_name}`:\n{obs}"})

        except Exception as e:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            logger.error("Agent execution failed: %s", e)
            trace_dicts = [asdict(t) for t in trace]
            return (
                SolveResponse(
                    answers=[],
                    answer_text="Chưa kết nối được vLLM offline",
                    question_type=q_type,
                    used_calculator=calc_used,
                    reasoning=(
                        f"Agent không kết nối được máy chủ LLM cục bộ tại {self.cfg.vllm_base_url} ({e}). "
                        "Các trích đoạn truy xuất ở Bước 0 vẫn được hiển thị bên dưới để bạn đối chiếu."
                    ),
                    citations=[f"Trang sách {r.chunk.book_page} (PDF {r.chunk.pdf_page})" for r in retrieved[:3]],
                    consensus="agent-offline-fallback",
                    calc_code=last_calc_code,
                    calc_output=last_calc_out,
                    retrieved_chunks=retrieved_payload,
                    latency_ms=latency_ms,
                    model=self.cfg.llm_model,
                    warning=f"Agent LLM error: {e}",
                ),
                trace_dicts,
            )

        payload = final_payload or {}
        option_checks = payload.get("option_checks", {}) if isinstance(payload.get("option_checks"), dict) else {}
        answers = _normalize_answers(
            payload.get("answers"),
            valid_keys=valid_keys,
            question_type=q_type,
            option_checks=option_checks,
            fallback_text=_strip_think_tags(last_raw_text),
        )
        reasoning = str(payload.get("reasoning") or _strip_think_tags(last_raw_text)).strip()
        citations = payload.get("citations", [])
        if not isinstance(citations, list) or not citations:
            citations = [f"Trang sách {r.chunk.book_page} (PDF {r.chunk.pdf_page})" for r in retrieved[:3]]
        else:
            citations = [str(c) for c in citations]

        answer_text = ", ".join(f"{a}. {options.get(a, '')}".strip() for a in answers) if answers else "Không xác định"
        latency_ms = int((time.perf_counter() - t0) * 1000)
        tool_steps_cnt = sum(1 for t in trace if t.step > 0)
        consensus_label = f"🤖 Agent ({tool_steps_cnt} bước · {len(trace)} tools)"
        trace_dicts = [asdict(t) for t in trace]

        return (
            SolveResponse(
                answers=answers,
                answer_text=answer_text,
                question_type=q_type,
                used_calculator=calc_used,
                reasoning=reasoning,
                citations=citations,
                consensus=consensus_label,
                option_checks=option_checks,
                calc_code=last_calc_code,
                calc_output=last_calc_out,
                retrieved_chunks=retrieved_payload,
                latency_ms=latency_ms,
                model=self.cfg.llm_model,
                warning=warning,
            ),
            trace_dicts,
        )
