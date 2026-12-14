"""
Principled Offline Tool Suite for the AI4Industry 2026 Technical RAG Agent.
Every tool is 100% offline, deterministic, bounded, and returns concise structured observations:
  1. search_textbook         - Hybrid Dual-BM25 + BGE-M3 + BGE-Reranker-v2-M3 search
  2. read_full_page          - Fetch full cleaned parent page (preserves tables & derivations)
  3. lookup_table_or_formula - Search specifically across Markdown tables & LaTeX formulas
  4. verify_option           - Targeted per-option textbook fact-check (killer for Multi-Select & T/F)
  5. python_calculator       - Sandboxed AST Python math executor (exact numerical accuracy)
  6. submit_final_answer     - Schema-validated terminal answer tool
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from .calculator import run_safe_calculation
from .retriever import HybridRetriever

# OpenAI-compatible tool schemas (native support in vLLM Qwen2.5/Qwen3 + JSON fallback)
TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_textbook",
            "description": (
                "Tìm kiếm nội dung liên quan trong toàn bộ 271 trang Giáo trình Mạng truyền thông công nghiệp "
                "(Hoàng Minh Sơn, 2006) bằng Hybrid Retrieval (Dual-BM25 + BGE-M3 + Reranker). "
                "Dùng khi cần tra cứu khái niệm, chuẩn giao thức, cấu trúc mạng hoặc thông số kỹ thuật."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Từ khóa hoặc câu truy vấn kỹ thuật cần tìm."},
                    "top_k": {"type": "integer", "description": "Số đoạn kết quả (1-8, mặc định 5).", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_full_page",
            "description": (
                "Đọc toàn bộ nội dung một trang sách gốc theo số trang sách (book_page) hoặc số trang PDF (pdf_page). "
                "Dùng khi trích đoạn tìm được bị cắt dở bảng biểu, công thức hoặc cần xem đầy đủ ngữ cảnh trang đó."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "page": {"type": "string", "description": "Số trang sách (VD: '19', '105', '166') hoặc 'pdf:34'."},
                },
                "required": ["page"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_table_or_formula",
            "description": (
                "Tra cứu chuyên biệt trong các bảng thông số kỹ thuật (Bảng 2.1–5.2: AWG, MBP IEC 1158-2, RS-485, "
                "Modbus, Foundation Fieldbus, Ethernet...) và các trang chứa công thức toán học (LaTeX)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "Tên bảng, chuẩn cáp hoặc đại lượng công thức cần tra."},
                },
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_option",
            "description": (
                "Truy xuất bằng chứng giáo trình nhắm riêng vào MỘT phương án (A, B, C hoặc D) để xác minh "
                "phương án đó ĐÚNG hay SAI. Đặc biệt hữu ích cho câu hỏi Chọn nhiều đáp án và Đúng/Sai."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "option_letter": {"type": "string", "description": "Chữ cái phương án: A, B, C hoặc D."},
                    "option_text": {"type": "string", "description": "Nội dung đầy đủ của phương án cần kiểm chứng."},
                    "question_context": {"type": "string", "description": "Tóm tắt ý hỏi chính của đề bài."},
                },
                "required": ["option_letter", "option_text", "question_context"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "python_calculator",
            "description": (
                "Thực thi đoạn mã Python tính toán trong sandbox offline (chỉ hỗ trợ thư viện chuẩn `math`). "
                "BẮT BUỘC dùng cho mọi câu hỏi có phép tính số học, căn bậc hai, đổi đơn vị (kbit/s, Mbit/s, μs, m, Ω, tỷ số)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Mã Python ngắn gọn, in kết quả rõ ràng bằng print(...)."},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_final_answer",
            "description": (
                "Chốt và gửi đáp án cuối cùng sau khi đã đủ bằng chứng từ giáo trình (và kết quả tính toán nếu có)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "answers": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Danh sách chữ cái đáp án đúng viết hoa (VD: ['A'] hoặc ['A', 'B', 'C']).",
                    },
                    "reasoning": {
                        "type": "string",
                        "description": "Giải thích ngắn gọn, chặt chẽ, nêu rõ căn cứ kỹ thuật và số liệu.",
                    },
                    "citations": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Danh sách trang sách trích dẫn (VD: ['Trang sách 19 (Mục 2.1)']).",
                    },
                    "option_checks": {
                        "type": "object",
                        "description": "Đánh giá độc lập từng phương án (bắt buộc cho câu chọn nhiều đáp án).",
                    },
                },
                "required": ["answers", "reasoning"],
            },
        },
    },
]


@dataclass
class ToolStep:
    step: int
    tool: str
    arguments: dict[str, Any]
    summary: str
    latency_ms: int
    ok: bool = True


class OfflineToolRegistry:
    """Executes all 6 offline tools cleanly against the loaded HybridRetriever & AST Sandbox."""

    def __init__(self, retriever: HybridRetriever):
        self.retriever = retriever
        # Pre-index chunks that contain Markdown tables or mathematical formulas
        self._table_formula_indices: set[int] = set()
        self._book_page_to_parent: dict[str, dict] = {}
        self._pdf_page_to_parent: dict[int, dict] = {}
        self._build_lookup_maps()

    def _build_lookup_maps(self) -> None:
        for pid, prec in self.retriever.parents.items():
            bp = str(prec.get("book_page", "")).strip()
            pp = int(prec.get("pdf_page", 0))
            if bp and bp not in self._book_page_to_parent:
                self._book_page_to_parent[bp] = prec
            if pp > 0:
                self._pdf_page_to_parent[pp] = prec

        for idx, ch in enumerate(self.retriever.chunks):
            txt = ch.text
            if (
                "|" in txt and "---" in txt
                or "$" in txt
                or re.search(r"(?:b[ảa]ng\s+\d+\.\d+|công thức|t_s|t_b|hamming|awg|ε|ω/m)", txt, re.I)
            ):
                self._table_formula_indices.add(idx)

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> tuple[str, str, bool]:
        """
        Execute a tool and return (observation_for_llm, short_summary_for_ui, ok).
        """
        if tool_name == "search_textbook":
            query = str(arguments.get("query", "")).strip()
            top_k = max(1, min(int(arguments.get("top_k", 5)), 8))
            hits = self.retriever.retrieve(query, top_k=top_k)
            if not hits:
                return "Không tìm thấy đoạn văn bản nào phù hợp.", "0 kết quả", True
            lines = []
            pages = []
            for i, h in enumerate(hits, start=1):
                pages.append(f"Tr.{h.chunk.book_page}")
                lines.append(f"[{i}] {h.chunk.context_header} (score={h.score:.3f})\n{h.chunk.text[:900]}")
            return "\n\n".join(lines), f"{len(hits)} đoạn ({', '.join(pages[:4])})", True

        if tool_name == "read_full_page":
            raw_p = str(arguments.get("page", "")).strip()
            rec = None
            if raw_p.lower().startswith("pdf:"):
                num = re.findall(r"\d+", raw_p)
                if num:
                    rec = self._pdf_page_to_parent.get(int(num[0]))
            else:
                num = re.findall(r"\d+", raw_p)
                if num:
                    rec = self._book_page_to_parent.get(num[0]) or self._pdf_page_to_parent.get(int(num[0]))
            if not rec:
                return f"Không tìm thấy trang '{raw_p}' trong giáo trình.", f"Không thấy trang {raw_p}", False
            obs = f"=== TOÀN TRANG GỐC {rec['context_header']} ===\n{rec['text'][:3600]}"
            return obs, f"Đã đọc toàn trang {rec['book_page']} ({len(rec['text'])} ký tự)", True

        if tool_name == "lookup_table_or_formula":
            topic = str(arguments.get("topic", "")).strip()
            hits = self.retriever.retrieve(f"Bảng công thức {topic}", extra_queries=[topic], top_k=12)
            # Prioritize chunks containing actual Markdown tables or LaTeX formulas
            prioritized = [h for h in hits if any(c in h.chunk.text for c in ("|", "$", "Bảng", "="))]
            selected = (prioritized or hits)[:4]
            if not selected:
                return "Không tìm thấy bảng hoặc công thức phù hợp.", "0 bảng/công thức", True
            blocks = []
            pages = []
            for h in selected:
                pages.append(f"Tr.{h.chunk.book_page}")
                body = h.parent_text[:2200] if h.parent_text else h.chunk.text
                blocks.append(f"--- {h.chunk.context_header} ---\n{body}")
            return "\n\n".join(blocks), f"Tìm thấy {len(selected)} bảng/công thức ({', '.join(pages)})", True

        if tool_name == "verify_option":
            letter = str(arguments.get("option_letter", "")).upper().strip()
            opt_text = str(arguments.get("option_text", "")).strip()
            q_ctx = str(arguments.get("question_context", "")).strip()
            hits = self.retriever.retrieve(f"{q_ctx} {opt_text}", extra_queries=[opt_text], top_k=3)
            if not hits:
                return f"Không tìm thấy trích dẫn rõ ràng cho phương án {letter}.", f"PA {letter}: không rõ", True
            blocks = [f"[{i}] {h.chunk.context_header}\n{h.chunk.text[:850]}" for i, h in enumerate(hits, start=1)]
            pages = ", ".join(f"Tr.{h.chunk.book_page}" for h in hits)
            return f"Bằng chứng cho phương án {letter} ({opt_text}):\n" + "\n\n".join(blocks), f"Kiểm chứng PA {letter} ({pages})", True

        if tool_name == "python_calculator":
            code = str(arguments.get("code", "")).strip()
            res = run_safe_calculation(code)
            if res.ok:
                parts = []
                if res.stdout:
                    parts.append(f"stdout:\n{res.stdout}")
                if res.variables:
                    parts.append(f"variables: {json.dumps(res.variables, ensure_ascii=False)}")
                obs = "\n".join(parts) or "(thực thi thành công, không có stdout)"
                short = (res.stdout.splitlines()[0][:80] if res.stdout else str(res.variables)[:80])
                return obs, f"Kết quả: {short}", True
            return f"LỖI CHẠY PYTHON: {res.error}. Hãy sửa code và gọi lại python_calculator.", f"Lỗi: {res.error[:60]}", False

        return f"Tool không tồn tại: {tool_name}", f"Unknown tool {tool_name}", False
