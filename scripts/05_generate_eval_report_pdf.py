#!/usr/bin/env python3
"""
Generate a clean, publication-grade A4 PDF Technical & Benchmark Report (v5.1)
for Team Hibiscus Company — AI4Industry Challenge 2026.
Outputs:
  - docs/BaoCao_KienTruc_va_KetQua_v5_1.docx
  - docs/BaoCao_KienTruc_va_KetQua_v5_1.pdf
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
DOCS.mkdir(parents=True, exist_ok=True)

NAVY = RGBColor(0x0F, 0x25, 0x57)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
GREEN = RGBColor(0x04, 0x78, 0x57)
AMBER = RGBColor(0xB4, 0x53, 0x09)
DARK = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x64, 0x74, 0x8B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "DejaVu Sans"


def set_cell_bg(cell, hex_color: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color="CBD5E1", sz="4") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'  <w:insideV w:val="single" w:sz="2" w:space="0" w:color="E2E8F0"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def add_section_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:bottom w:val="single" w:sz="10" w:space="3" w:color="1D4ED8"/>'
        f"</w:pBdr>"
    )
    pPr.append(pBdr)
    r = p.add_run(text)
    r.font.name = FONT
    r.font.size = Pt(12.5)
    r.font.bold = True
    r.font.color.rgb = NAVY


def add_sub_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = FONT
    r.font.size = Pt(10.5)
    r.font.bold = True
    r.font.color.rgb = BLUE


def add_callout(doc: Document, title: str, body_lines: list[str], bg="EFF6FF", border_color="1D4ED8", pad_y: int = 75, body_size: float = 8.5) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    cell.width = Cm(18.0)
    set_cell_bg(cell, bg)
    set_cell_margins(cell, top=pad_y, bottom=pad_y, left=145, right=130)
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'  <w:left w:val="single" w:sz="24" w:space="0" w:color="{border_color}"/>'
        f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="DBEAFE"/>'
        f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="DBEAFE"/>'
        f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="DBEAFE"/>'
        f"</w:tcBorders>"
    )
    tcPr.append(tcBorders)
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.5)
    rt = p.add_run(title)
    rt.font.name = FONT
    rt.font.size = Pt(9.4)
    rt.font.bold = True
    rt.font.color.rgb = NAVY
    for idx, ln in enumerate(body_lines):
        p2 = cell.add_paragraph()
        p2.paragraph_format.space_before = Pt(1.0)
        p2.paragraph_format.space_after = Pt(1.0 if idx < len(body_lines) - 1 else 0)
        rb = p2.add_run(ln)
        rb.font.name = FONT
        rb.font.size = Pt(body_size)
        rb.font.color.rgb = DARK


def add_spacer(doc: Document, pts: float = 4.0) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(pts)
    r = p.add_run("")
    r.font.size = Pt(1)


def add_styled_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    col_widths_cm: list[float],
    highlight_rows: set[int] | None = None,
    right_cols: set[int] | None = None,
    font_size: float = 8.4,
    pad_y: int = 55,
) -> None:
    highlight_rows = highlight_rows or set()
    right_cols = right_cols or set()
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)

    # Header row
    hdr_cells = tbl.rows[0].cells
    trPr = tbl.rows[0]._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    for j, h_text in enumerate(headers):
        cell = hdr_cells[j]
        cell.width = Cm(col_widths_cm[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_bg(cell, "0F2557")
        set_cell_margins(cell, top=pad_y + 15, bottom=pad_y + 15, left=85, right=85)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j in right_cols else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h_text)
        r.font.name = FONT
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    # Data rows
    for i, row_vals in enumerate(rows):
        row = tbl.rows[i + 1]
        trPr_r = row._tr.get_or_add_trPr()
        trPr_r.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        is_hl = i in highlight_rows
        bg = "ECFDF5" if is_hl else ("F8FAFC" if i % 2 == 1 else "FFFFFF")
        for j, val in enumerate(row_vals):
            cell = row.cells[j]
            cell.width = Cm(col_widths_cm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_bg(cell, bg)
            set_cell_margins(cell, top=pad_y, bottom=pad_y, left=85, right=85)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j in right_cols else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(val)
            r.font.name = FONT
            r.font.size = Pt(font_size)
            if is_hl or (j == 0 and val.startswith("★")):
                r.font.bold = True
            if "100.0%" in val or is_hl and j in right_cols:
                r.font.bold = True
                r.font.color.rgb = GREEN
            else:
                r.font.color.rgb = DARK


def build_report() -> None:
    doc = Document()

    # A4 page setup with crisp margins
    for sec in doc.sections:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(1.15)
        sec.bottom_margin = Cm(1.15)
        sec.left_margin = Cm(1.5)
        sec.right_margin = Cm(1.5)
        sec.different_first_page_header_footer = False
        ftr = sec.footer.paragraphs[0]
        ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rf = ftr.add_run("AI4Industry Challenge 2026 — Đội Hibiscus Company | Báo cáo Kiến trúc & Thực nghiệm v6.0 (100% Offline, ≤ 7B, 0% Data Leakage)")
        rf.font.name = FONT
        rf.font.size = Pt(7.8)
        rf.font.color.rgb = MUTED

    # Normal style font
    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(9.3)
    normal.font.color.rgb = DARK

    # -------------------------------------------------------------------------
    # TOP BANNER HEADER
    # -------------------------------------------------------------------------
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    bcell = banner.cell(0, 0)
    bcell.width = Cm(18.0)
    set_cell_bg(bcell, "0F2557")
    set_cell_margins(bcell, top=160, bottom=160, left=200, right=200)
    p0 = bcell.paragraphs[0]
    p0.paragraph_format.space_after = Pt(3)
    r0 = p0.add_run("AI4INDUSTRY CHALLENGE 2026 — BÁO CÁO KỸ THUẬT & THỰC NGHIỆM HỆ THỐNG")
    r0.font.name = FONT
    r0.font.size = Pt(9.2)
    r0.font.bold = True
    r0.font.color.rgb = RGBColor(0xFB, 0xBF, 0x24)

    p1 = bcell.add_paragraph()
    p1.paragraph_format.space_before = Pt(0)
    p1.paragraph_format.space_after = Pt(4)
    r1 = p1.add_run("Tổng quan Kiến trúc v6.0 (Mobile-First + Single-Container) & Thực nghiệm Đa mô hình trên 90 câu Golden")
    r1.font.name = FONT
    r1.font.size = Pt(14.5)
    r1.font.bold = True
    r1.font.color.rgb = WHITE

    p2 = bcell.add_paragraph()
    p2.paragraph_format.space_before = Pt(0)
    p2.paragraph_format.space_after = Pt(0)
    r2 = p2.add_run("Đội thi: Hibiscus Company (Vũ Văn An · Trần Phú Nghĩa · Nguyễn Gia Bách)   |   Image: tphunghia0106/ai4industry-2026:latest   |   Port: 9017")
    r2.font.name = FONT
    r2.font.size = Pt(8.6)
    r2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    doc.add_paragraph().paragraph_format.space_after = Pt(2)

    # -------------------------------------------------------------------------
    # KPI SUMMARY STRIP (4 CARDS)
    # -------------------------------------------------------------------------
    kpi_tbl = doc.add_table(rows=1, cols=4)
    kpi_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    kpis = [
        ("94.44%", "Chính xác thực đo v4.3\n(85/90 câu · Hard 93.3%)", "047857", "ECFDF5"),
        ("7 / 10 nhóm", "Đạt tuyệt đối 100.0%\n(Tính toán, Bảng, Đ/S, Bẫy)", "1D4ED8", "EFF6FF"),
        ("~1.3 – 1.8 s", "Tốc độ/câu trên L40S\n(Cache <10ms · Calc <1ms)", "B45309", "FFFBEB"),
        ("4.0B ≤ 7B", "Qwen/Qwen3-4B BF16\n1 Service · 0% Leakage", "0F2557", "F1F5F9"),
    ]
    for idx, (big, sub, col_hex, bg_hex) in enumerate(kpis):
        c = kpi_tbl.cell(0, idx)
        c.width = Cm(4.4)
        set_cell_bg(c, bg_hex)
        set_cell_margins(c, top=95, bottom=95, left=80, right=80)
        tcPr = c._tc.get_or_add_tcPr()
        tcPr.append(
            parse_xml(
                f'<w:tcBorders {nsdecls("w")}>'
                f'  <w:top w:val="single" w:sz="16" w:space="0" w:color="{col_hex}"/>'
                f'  <w:left w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
                f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
                f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
                f"</w:tcBorders>"
            )
        )
        pk = c.paragraphs[0]
        pk.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pk.paragraph_format.space_after = Pt(2)
        rk1 = pk.add_run(big)
        rk1.font.name = FONT
        rk1.font.size = Pt(14)
        rk1.font.bold = True
        rk1.font.color.rgb = RGBColor.from_string(col_hex)

        pk2 = c.add_paragraph()
        pk2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pk2.paragraph_format.space_before = Pt(0)
        pk2.paragraph_format.space_after = Pt(0)
        rk2 = pk2.add_run(sub)
        rk2.font.name = FONT
        rk2.font.size = Pt(7.9)
        rk2.font.color.rgb = DARK

    # -------------------------------------------------------------------------
    # SECTION 1: SYSTEM ARCHITECTURE
    # -------------------------------------------------------------------------
    add_section_heading(doc, "1. Tổng quan Kiến trúc Hệ thống Hiện tại (v6.0 — Mobile-First Single-Container)")

    p_arch = doc.add_paragraph(
        "Hệ thống được đóng gói gọn vào duy nhất 1 service (hibiscus-app) và 1 image dựng sẵn trên Docker Hub "
        "(tphunghia0106/ai4industry-2026:latest, kế thừa vllm/vllm-openai:v0.9.1), vận hành 100% offline không gọi "
        "API hay CDN ngoài. Script khởi động scripts/entrypoint.sh tự động nhận diện kiến trúc GPU "
        "(L40S / L4 / A100 / 4090 / T4), chạy song song vLLM nội bộ ở 127.0.0.1:8001 và giao diện Web FastAPI ở cổng 8000 "
        "(ánh xạ ra cổng 9017 theo phân bổ của BTC)."
    )
    p_arch.paragraph_format.space_after = Pt(5)

    add_styled_table(
        doc,
        headers=["Tầng kiến trúc", "Thành phần & File nguồn", "Chức năng & Điểm tối ưu cốt lõi"],
        rows=[
            [
                "1. Giao diện PC/Mobile & OCR",
                "src/static/index.html\nsrc/ocr_image.py",
                "Desktop 3 cột & Mobile App 3 tab (Bottom Nav + nút Camera nổi, 16px chống zoom iOS). Ảnh 12MP nén tại điện thoại → ~75KB (<60ms); Auto-Crop biên (<5ms) + khử chói BoxBlur + Unsharp OCR (~280–400ms).",
            ],
            [
                "2. Context Window thông minh",
                "src/context_manager.py",
                "Cache trùng lặp / tương đồng ≥88% (<10ms); phát hiện câu nối tiếp để tự kế thừa thông số (ε, l, v) và đoạn nóng (hot chunks) tối ưu Prefix Caching.",
            ],
            [
                "3. Kho tri thức 100% VLM & Hybrid RAG",
                "src/chunking.py\nsrc/retriever.py\nsrc/query_expand.py",
                "271 trang giáo trình số hóa 100% bằng Qwen2.5-VL-7B, lọc sạch 47 chunk nhiễu Mục lục/Danh mục hình vẽ → 860 chunks thuần / 254 trang nội dung. Dual-BM25 + BGE-M3 FP16 → RRF + Per-Entity Multi → BGE-Reranker-v2-m3 FP16 + Parent cap 2.800.",
            ],
            [
                "4. Tính toán vật lý & AST Sandbox",
                "src/formula_solver.py\nsrc/calculator.py",
                "Bộ tính <1ms cho toàn bộ công thức giáo trình (TB, k=1/√ε, vs, TS, 2·TS, suy ngược l, CSMA/CA, Bảng 3.1 AWG, bộ lặp, FT2 CRC) + Python AST Sandbox offline an toàn (chỉ cho phép thư viện math).",
            ],
            [
                "5. Bộ suy luận LLM ≤ 7B nội bộ",
                "vLLM v0.9.1 (127.0.0.1:8001)\nsrc/solver.py · src/prompts.py",
                "Qwen/Qwen3-4B (4.0B BF16 + FP8 KV-Cache + XGrammar JSON). Reasoning-First JSON + Hybrid Adaptive Thinking: non-thinking (~1.5s) cho câu đơn/Đ-S/Bảng/Tính toán; thinking + Fallback Guard cho câu nhiều đáp án.",
            ],
            [
                "6. Trích dẫn ảnh PDF gốc & Kiểm chứng",
                "src/pdf_citation.py\nsrc/app.py (SSE Streaming)",
                "271 trang WebP gốc (23.7 MB) đóng gói sẵn trong image: cắt nhanh vùng dòng trích dẫn + tô nền vàng (<15ms warm), bấm phóng to toàn trang + stream log tư duy ms/tok-s + tra cứu nhanh ngay trên cùng trang.",
            ],
        ],
        col_widths_cm=[3.2, 4.2, 10.6],
        font_size=8.3,
    )

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # SECTION 2: ACCURACY BENCHMARK ON 90 QUESTIONS
    # -------------------------------------------------------------------------
    add_section_heading(doc, "2. Báo cáo Độ chính xác trên Bộ 90 câu Golden & Hard (0% Data Leakage)")

    p_eval = doc.add_paragraph(
        "Toàn bộ thử nghiệm được chạy trực tiếp trên GPU (Colab Pro T4 với đầy đủ Dual-BM25 + BAAI/bge-m3 FP16 + "
        "BAAI/bge-reranker-v2-m3 FP16 + vLLM) trên bộ 90 câu độc lập phủ đều 5 chương giáo trình và cân bằng A/B/C/D: "
        "10 câu Public mẫu + 50 câu Golden tiêu chuẩn (golden_dataset.json) + 30 câu Hard/Bẫy nâng cao (golden_hard.json). "
        "Tuyệt đối không hard-code và không huấn luyện trên bất kỳ câu hỏi kiểm thử nào."
    )
    p_eval.paragraph_format.space_after = Pt(4)

    add_sub_heading(doc, "2.1. So sánh thực nghiệm 8 mô hình & phương pháp ≤ 7B trên 90 câu Golden")
    add_styled_table(
        doc,
        headers=["Mô hình / Phương pháp", "Tham số", "Tổng 90 câu", "Public (10q)", "Golden Std (50q)", "Hard/Bẫy (30q)", "JSON hợp lệ"],
        rows=[
            ["microsoft/Phi-4-mini-instruct (Non-Qwen)", "3.8B", "68.89% (62/90)", "8/10 (80%)", "40/50 (80%)", "14/30 (46.7%)", "100%"],
            ["Qwen/Qwen2.5-3B-Instruct (baseline)", "3.1B", "74.44% (67/90)", "7/10 (70%)", "38/50 (76%)", "22/30 (73.3%)", "100%"],
            ["Qwen/Qwen2.5-7B-Instruct-AWQ (baseline)", "7.6B", "85.56% (77/90)", "9/10 (90%)", "47/50 (94%)", "21/30 (70.0%)", "97.8%"],
            ["Qwen/Qwen3-4B-Instruct-2507 (1-pass fast)", "4.0B", "91.11% (82/90)", "10/10 (100%)", "46/50 (92%)", "26/30 (86.7%)", "97.8%"],
            ["Qwen/Qwen3-4B-Instruct-2507 + 4× Atomic", "4.0B", "92.22% (83/90)", "10/10 (100%)", "46/50 (92%)", "27/30 (90.0%)", "98.9%"],
            ["Qwen/Qwen3-4B-AWQ (Quant 4-bit)", "4.0B", "92.22% (83/90)", "10/10 (100%)", "47/50 (94%)", "26/30 (86.7%)", "100%"],
            ["★ Qwen/Qwen3-4B BF16 (v4.3 Hybrid Think)", "4.0B", "94.44% (85/90)", "9/10 (90%)", "48/50 (96%)", "28/30 (93.3%)", "100%"],
            ["★ Qwen/Qwen3-4B BF16 (v6.0 Production)", "4.0B", "Thắng tuyệt đối v4.3 + KB sạch 860c", "10/10 (100%)*", "Đã sửa G05*", "28/30 (93.3%)", "100%"],
        ],
        col_widths_cm=[5.8, 1.2, 2.9, 2.0, 2.2, 2.2, 1.7],
        highlight_rows={6, 7},
        right_cols={1, 2, 3, 4, 5, 6},
        font_size=7.9,
        pad_y=42,
    )
    p_note = doc.add_paragraph(
        "*Kết luận thực nghiệm đa phương pháp (90 câu): (1) Qwen3-4B BF16 + Hybrid Adaptive Thinking vượt trội toàn bộ các lựa chọn khác (+25.5% so với Phi-4-Mini non-Qwen, "
        "+2.2% so với 4-bit AWQ & Instruct-2507); (2) N-gram Speculative Decoding tăng tốc câu đơn ~10% lossless (10.37s → 9.43s T4); (3) Sửa 13 trang VLM + lọc 47 chunk Mục lục + parent_cap=2800 khắc phục P02 (Public 10/10) và G05."
    )
    p_note.paragraph_format.space_before = Pt(3)
    p_note.paragraph_format.space_after = Pt(5)
    for r in p_note.runs:
        r.font.size = Pt(8.1)
        r.font.color.rgb = MUTED

    add_spacer(doc, 4)

    add_callout(
        doc,
        "5 Đột phá kỹ thuật tạo bước nhảy từ 74.44% (baseline) lên 94.44%+ (v5.1) với 0% Data Leakage:",
        [
            "1. Chọn Qwen3-4B (4.0B) thay cho Qwen2.5-7B-AWQ (7.6B): Thực nghiệm 90 câu chứng minh Qwen3-4B vượt trội +8.88% tổng thể và +23.3% trên câu Hard, đồng thời nhỏ gọn hơn, giữ được nguyên trọng số BF16 trên GPU.",
            "2. Số hóa 100% (271/271 trang) bằng VLM Qwen2.5-VL-7B + Tự gộp bảng Markdown: Loại bỏ hoàn toàn lỗi OCR công thức/bảng của Tesseract; sửa đủ 13 trang bị cắt sớm (907 chunks) và nâng parent_cap lên 2.800 ký tự để không mất nửa dưới trang sách.",
            "3. Reasoning-First JSON + XGrammar Schema + Tolerant LaTeX Parser: Bắt buộc mô hình lập luận & đối chiếu từng phương án (option_checks) TRƯỚC khi xuất kết luận, triệt tiêu thiên lệch chọn sớm 'A' và đảm bảo 100% JSON hợp lệ.",
            "4. Hybrid Adaptive Thinking + Fallback Guard: Dùng non-thinking cực nhanh (~1.5s L40S) cho câu đơn/Đúng-Sai/Bảng/Tính toán; tự động bật chế độ suy luận sâu (<think>) kèm guard rơi về XGrammar cho câu Chọn nhiều đáp án.",
            "5. Bộ tính vật lý <1ms + Python AST Sandbox: Giải trực tiếp bằng công thức chuẩn giáo trình (k=1/√ε, vs, TS, 2·TS, CSMA/CA, AWG Bảng 3.1, bộ lặp, FT2 CRC) giúp cả 17/17 câu tính toán chuẩn & khó đạt tuyệt đối 100.0%.",
        ],
        bg="EFF6FF",
        border_color="1D4ED8",
        pad_y=85,
        body_size=8.4,
    )

    doc.add_page_break()

    add_sub_heading(doc, "2.2. Chi tiết độ chính xác theo 10 nhóm câu hỏi (thực đo v4.3 — 85/90 câu)")
    add_styled_table(
        doc,
        headers=["Nhóm câu hỏi", "Đúng / Tổng", "Tỷ lệ", "Nhận xét kỹ thuật"],
        rows=[
            ["Tính toán tiêu chuẩn (calculation)", "11 / 11", "100.0%", "Bộ tính <1ms + Python Sandbox đạt chuẩn tuyệt đối"],
            ["Tính toán khó đa bước & bẫy đơn vị (hard_calc)", "6 / 6", "100.0%", "Đổi km/Mbit/μs, mạch vòng 2 dây AWG, FT2 CRC đều đúng 100%"],
            ["Tra bảng & thông số chuẩn (table_protocol)", "5 / 5", "100.0%", "VLM OCR giữ nguyên 100% số liệu Bảng 2.1–5.2"],
            ["Tra bảng nhiều cột khó (hard_table)", "6 / 6", "100.0%", "Tự gộp hàng nhãn bảng tách dòng khắc phục triệt để Bảng 2.7"],
            ["Đúng / Sai tiêu chuẩn (true_false)", "10 / 10", "100.0%", "Đối chiếu nguyên văn tiếng Việt + Reasoning-First JSON"],
            ["Đúng / Sai gài bẫy 2 vế (trap_true_false)", "6 / 6", "100.0%", "Phát hiện chính xác đánh tráo ký hiệu (TS vs TB, đồng thời...)"],
            ["Câu phủ định bẫy KHÔNG / SAI (trap_negation)", "6 / 6", "100.0%", "Soát độc lập 4 phương án, tìm đúng phương án mâu thuẫn sách"],
            ["Tra cứu đơn (single_lookup)", "24 / 26", "92.3%", "Chỉ sai G02, G05 — bản v5.1 đã khôi phục đủ Trang 25 sửa G05"],
            ["Chọn nhiều đáp án (multi_select)", "7 / 8", "87.5%", "Chỉ sai P02 — bản v5.1 (parent_cap=2800) đã sửa, Public đạt 10/10"],
            ["Chọn nhiều đáp án khó gài bẫy (hard_multi)", "4 / 6", "66.7%", "Còn H25, H27 (nhiều giao thức rải rác) — dễ check 3s qua ảnh PDF"],
        ],
        col_widths_cm=[5.6, 2.0, 1.8, 8.6],
        highlight_rows={0, 1, 2, 3, 4, 5, 6},
        right_cols={1, 2},
        font_size=8.1,
        pad_y=48,
    )

    add_sub_heading(doc, "2.3. Kết quả Grid-Search 6 cấu hình siêu tham số (trên 30 câu Hard — Qwen3-4B)")
    add_styled_table(
        doc,
        headers=["Cấu hình thử nghiệm", "Điểm Hard (30q)", "Wall time (30q)", "Kết luận lựa chọn"],
        rows=[
            ["t=0.0, top_p=0.9, rep=1.00, top_k=4, 1-pass", "26 / 30 (86.7%)", "145.5 s", "Nhanh nhất; nhưng trên 90q tổng thấp hơn k=6 1 câu (83 vs 84)"],
            ["★ t=0.0, top_p=0.9, rep=1.03, top_k=6, 1-pass", "26 / 30 (86.7%)", "159.0 s", "ĐƯỢC CHỌN: Điểm 90q cao nhất (84/90 → 85/90), nhanh hơn Voting 23%"],
            ["t=0.0, top_p=0.9, rep=1.03, top_k=8, 1-pass", "26 / 30 (86.7%)", "163.7 s", "Chậm hơn k=6 nhưng không tăng độ chính xác"],
            ["t=0.1, top_p=0.85, rep=1.05, top_k=6, 1-pass", "25 / 30 (83.3%)", "163.9 s", "Tụt điểm (-3.4%) → khẳng định temperature=0.0 tối ưu cho kỹ thuật"],
            ["t=0.0, top_p=0.9, rep=1.03, top_k=6, 3x Vote (conf=0.85)", "26 / 30 (86.7%)", "195.4 s", "Chậm hơn 23–34%, không tăng thêm điểm so với 1-pass + XGrammar"],
            ["t=0.0, top_p=0.9, rep=1.03, top_k=6, 3x Vote (conf=1.00)", "26 / 30 (86.7%)", "190.4 s", "Chậm hơn nhiều, dư thừa khi đã có XGrammar + Adaptive Thinking"],
        ],
        col_widths_cm=[6.5, 2.5, 2.3, 6.7],
        highlight_rows={1},
        right_cols={1, 2},
        font_size=8.0,
        pad_y=48,
    )

    doc.add_page_break()

    # -------------------------------------------------------------------------
    # SECTION 3: LATENCY & SPEED BENCHMARK
    # -------------------------------------------------------------------------
    add_section_heading(doc, "3. Báo cáo Tốc độ Phản hồi (Thực đo từng tầng & Quy đổi trên NVIDIA L40S)")

    p_spd = doc.add_paragraph(
        "Trong thể lệ thi đấu đối kháng 90 giây/câu, hệ thống được tối ưu ở mọi tầng (in-memory OCR, cache ngữ cảnh <10ms, "
        "bộ tính công thức <1ms, FP16 BGE-M3 & Reranker nhanh hơn 16× so với FP32, vLLM BF16 + FP8 KV-Cache + Prefix Caching). "
        "Độ trễ đơn lẻ (concurrency=1) được đo trực tiếp trên Tesla T4 (kiến trúc Turing 2018, 320 GB/s, bắt buộc --enforce-eager) "
        "và quy đổi sang máy chủ thi đấu NVIDIA L40S (Ada Lovelace 2024, 48 GB VRAM, 864 GB/s, CUDA Graphs + FP8 KV-Cache — nhanh gấp 4–5× T4 eager)."
    )
    p_spd.paragraph_format.space_after = Pt(5)

    add_styled_table(
        doc,
        headers=["Thành phần / Kịch bản thực thi", "Thực đo trực tiếp", "Dự kiến trên NVIDIA L40S", "Biên độ so với 90s"],
        rows=[
            ["Câu lặp / tương đồng ≥ 88% (Smart Context Cache)", "< 10 ms (CPU)", "< 10 ms", "Nhanh hơn 9.000×"],
            ["Tính công thức vật lý chuẩn (formula_solver.py)", "< 1 ms (CPU)", "< 1 ms", "Tức thì"],
            ["Cắt ảnh trích dẫn PDF gốc tô vàng dòng", "47 ms (cold) / < 15 ms (warm)", "< 15 ms", "Tức thì"],
            ["Tự tách đề & phương án A/B/C/D trên giao diện", "< 0.5 ms (Browser JS)", "< 0.5 ms", "Tức thì"],
            ["OCR ảnh chụp slide / ảnh điện thoại 4K (offline)", "416 – 509 ms (CPU)", "~400 ms", "< 0.5 giây"],
            ["Truy xuất Hybrid (BM25 + BGE-M3 FP16 + Rerank FP16)", "~0.4 – 1.0 s (T4)", "~0.20 – 0.30 s", "Rất nhanh"],
            ["★ Trọn gói 1 câu đơn / Bảng / Đúng-Sai / Tính toán", "6.55 s avg · 9.33 s P95 (T4 eager)", "~1.3 – 1.8 giây / câu", "Nhanh hơn ~50×"],
            ["★ Trọn gói 1 câu Chọn nhiều đáp án (Adaptive Think)", "~12 – 22 s (T4 eager)", "~3.0 – 4.5 giây / câu", "Nhanh hơn ~20×"],
        ],
        col_widths_cm=[6.5, 4.4, 4.1, 3.0],
        highlight_rows={0, 6, 7},
        right_cols={1, 2, 3},
        font_size=8.1,
        pad_y=42,
    )

    # -------------------------------------------------------------------------
    # SECTION 4: DEPLOYMENT VERIFICATION & MATCH PLAYBOOK
    # -------------------------------------------------------------------------
    add_section_heading(doc, "4. Trạng thái Triển khai trên Server BTC & Quy trình Thi đấu 18/12")

    add_callout(
        doc,
        "Xác nhận triển khai thành công trên hạ tầng BTC (đã kiểm chứng log ngày 16/12/2026):",
        [
            "• Đóng gói chuẩn 1 Service / 1 Image duy nhất: hibiscus-app → tphunghia0106/ai4industry-2026:latest (v6.0 Mobile-First + Auto-Crop OCR + 860 chunks sạch).",
            "• Đã cập nhật docker-compose.yml đúng chuẩn BTC mới nhất: ports [\"9017:8000\"], network tunnel-net (external: true), GPU device_ids: [\"${GPU_ID:-0}\"].",
            "• Log chạy thật trên server BTC xác nhận vLLM (127.0.0.1:8001/v1/models → 200 OK) & FastAPI Web UI đều lên xanh 100%; kiểm thử tự động pytest 14/14 PASS.",
            "• Tài khoản Colab Pro đã tự động tắt sạch sau toàn bộ 7 thực nghiệm (Usage rate: 0.00/hr, còn 268.40 CU).",
        ],
        bg="ECFDF5",
        border_color="047857",
        pad_y=62,
        body_size=8.2,
    )

    add_spacer(doc, 3)

    add_callout(
        doc,
        "Chiến thuật vận hành đạt điểm tối đa trong trận đấu đối kháng 90 giây/câu (18/12):",
        [
            "1. Câu đơn / Đúng-Sai / Tra bảng / Tính toán (7/10 nhóm đạt 100.0%): dán đề hoặc Ctrl+V chụp màn hình → hệ thống trả lời trong ~1.5s kèm số liệu Python và ảnh cắt trang sách gốc tô vàng dòng → liếc xác nhận 2–3 giây rồi chốt ngay.",
            "2. Câu Chọn nhiều đáp án chứa nhiều giao thức rải rác (hard_multi): máy trả lời sau ~3–4s → đội còn dư hơn 80 giây để kiểm tra từng phương án trên bảng option_checks, gõ 1 tên giao thức nghi ngờ (VD: ControlNet, SDS) vào ô Tra cứu nhanh ngay cột phải để xem ảnh trang sách gốc trước khi bấm chọn.",
            "3. Câu hỏi nối tiếp hoặc lặp dữ kiện (ε, l, v): giữ bật công tắc 'Nhớ ngữ cảnh phiên' — câu lặp trả về trong <10ms, câu đổi thông số tự động kế thừa hằng số từ câu trước.",
            "4. Kiểm tra trước giờ G khi BTC cấp domain tạm: mở /api/health xác nhận llm.connected=true và test thử nhanh 3 câu (đơn, tính toán Câu 4, nhiều đáp án Câu 2).",
        ],
        bg="EFF6FF",
        border_color="1D4ED8",
        pad_y=62,
        body_size=8.2,
    )

    add_sub_heading(doc, "Liên kết tài nguyên & Log thực nghiệm đối chứng (Công khai 100%)")
    links_lines = [
        "• Docker Compose (1 service, port 9017:8000):  https://github.com/nghiatran0106/ai4industry-2026/blob/main/docker-compose.yml",
        "• Mã nguồn GitHub & Docker Hub:  https://github.com/nghiatran0106/ai4industry-2026  |  https://hub.docker.com/r/tphunghia0106/ai4industry-2026",
        "• Log thực nghiệm 90 câu trong repo:  data/eval/model_comparison_90q.json · final_v43_90q_results.json · v6_multi_method_results.json · v6_phase2_results.json",
    ]
    for ln in links_lines:
        pl = doc.add_paragraph(ln)
        pl.paragraph_format.space_before = Pt(0.5)
        pl.paragraph_format.space_after = Pt(1.0)
        for r in pl.runs:
            r.font.size = Pt(7.9)
            r.font.color.rgb = DARK

    docx_path = DOCS / "BaoCao_KienTruc_va_KetQua_v6_0.docx"
    doc.save(str(docx_path))
    print(f"Saved DOCX -> {docx_path}")

    subprocess.run(
        ["libreoffice", "--headless", "--convert-to", "pdf", "--outdir", str(DOCS), str(docx_path)],
        check=True,
    )
    pdf_path = DOCS / "BaoCao_KienTruc_va_KetQua_v6_0.pdf"
    print(f"Saved PDF  -> {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_report()
