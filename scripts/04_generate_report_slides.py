#!/usr/bin/env python3
"""
Generate the official 16:9 Technical Report Slide Deck (.pptx + .pdf)
for AI4Industry Challenge 2026.
"""

import subprocess
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
DOCS.mkdir(parents=True, exist_ok=True)

# Palette matching HaUI AI4Industry aesthetic (deep navy + gold accent + clean light canvas)
NAVY = RGBColor(0x0D, 0x25, 0x54)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
LIGHT_BG = RGBColor(0xF1, 0xF5, 0xF9)
CARD_BG = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
GOLD = RGBColor(0xF5, 0x9E, 0x0B)
GREEN = RGBColor(0x05, 0x96, 0x69)
RED = RGBColor(0xDC, 0x26, 0x26)
TEXT = RGBColor(0x0F, 0x17, 0x2A)
MUTED = RGBColor(0x47, 0x55, 0x69)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "DejaVu Sans"


def set_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, subtitle: str, page_num: int):
    set_bg(slide, LIGHT_BG)
    # Top navy bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Gold accent bar
    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.95), Inches(13.333), Inches(0.06))
    accent.fill.solid()
    accent.fill.fore_color.rgb = GOLD
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.14), Inches(11.15), Inches(0.75))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT
    p.font.size = Pt(18.5)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.space_before = Pt(3)
    p2.text = subtitle
    p2.font.name = FONT
    p2.font.size = Pt(11)
    p2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # Slide number
    nb = slide.shapes.add_textbox(Inches(11.8), Inches(0.28), Inches(1.1), Inches(0.4))
    p_num = nb.text_frame.paragraphs[0]
    p_num.text = f"{page_num:02d} / 10"
    p_num.alignment = PP_ALIGN.RIGHT
    p_num.font.name = FONT
    p_num.font.size = Pt(12)
    p_num.font.bold = True
    p_num.font.color.rgb = GOLD


def add_card(slide, left, top, width, height, title="", title_color=NAVY, fill_color=CARD_BG, border_color=BORDER):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.adjustments[0] = 0.04
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.color.rgb = border_color
    shape.line.width = Pt(1)
    if title:
        tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.12), Inches(width - 0.36), Inches(0.4))
        p = tb.text_frame.paragraphs[0]
        p.text = title
        p.font.name = FONT
        p.font.size = Pt(13)
        p.font.bold = True
        p.font.color.rgb = title_color
    return shape


def add_bullets(slide, left, top, width, height, items, font_size=12, color=TEXT, space_after=6):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        if isinstance(item, tuple):
            lead, body = item
            r1 = p.add_run()
            r1.text = "• " + lead + " "
            r1.font.name = FONT
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = color
        else:
            p.text = "• " + item
            p.font.name = FONT
            p.font.size = Pt(font_size)
            p.font.color.rgb = color


def add_flow_box(slide, left, top, w, h, title, body, bg=NAVY, fg=WHITE):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(w), Inches(h))
    box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = bg
    box.line.fill.background()
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    p.text = title
    p.font.name = FONT
    p.font.size = Pt(12)
    p.font.bold = True
    p.font.color.rgb = fg
    if body:
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        p2.space_before = Pt(4)
        p2.text = body
        p2.font.name = FONT
        p2.font.size = Pt(10)
        p2.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0) if fg == WHITE else MUTED
    return box


def add_arrow(slide, left, top, w=0.35, h=0.25):
    arr = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(left), Inches(top), Inches(w), Inches(h))
    arr.fill.solid()
    arr.fill.fore_color.rgb = GOLD
    arr.line.fill.background()


def build_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: COVER
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, NAVY)
    # Gold vertical accent
    bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.85), Inches(1.4), Inches(0.12), Inches(3.8))
    bar.fill.solid()
    bar.fill.fore_color.rgb = GOLD
    bar.line.fill.background()
    # Bottom strip
    bot = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(7.1), Inches(9.5), Inches(0.4))
    bot.fill.solid()
    bot.fill.fore_color.rgb = GOLD
    bot.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(1.25), Inches(1.4), Inches(11.0), Inches(4.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "BÁO CÁO KỸ THUẬT HỆ THỐNG"
    p.font.name = FONT
    p.font.size = Pt(18)
    p.font.bold = True
    p.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)

    p2 = tf.add_paragraph()
    p2.space_before = Pt(14)
    p2.text = "AI4INDUSTRY CHALLENGE 2026"
    p2.font.name = FONT
    p2.font.size = Pt(40)
    p2.font.bold = True
    p2.font.color.rgb = GOLD

    p3 = tf.add_paragraph()
    p3.space_before = Pt(14)
    p3.text = "Hệ thống Trợ lý Kỹ thuật Công nghiệp Offline\nỨng dụng Hybrid RAG, Router 3 Dạng Câu Hỏi, Python Sandbox & LLM ≤ 7B"
    p3.font.name = FONT
    p3.font.size = Pt(20)
    p3.font.color.rgb = WHITE

    p4 = tf.add_paragraph()
    p4.space_before = Pt(24)
    p4.text = "Đội thi: HIBISCUS COMPANY"
    p4.font.name = FONT
    p4.font.size = Pt(16)
    p4.font.bold = True
    p4.font.color.rgb = GOLD

    p5 = tf.add_paragraph()
    p5.space_before = Pt(6)
    p5.text = "Thành viên: Vũ Văn An  ·  Trần Phú Nghĩa  ·  Nguyễn Gia Bách"
    p5.font.name = FONT
    p5.font.size = Pt(14)
    p5.font.color.rgb = WHITE

    p6 = tf.add_paragraph()
    p6.space_before = Pt(18)
    p6.text = "Tri thức nền: Giáo trình Mạng truyền thông công nghiệp (Hoàng Minh Sơn, 2006 — 271 trang)\nHạ tầng triển khai: Docker Compose (vLLM BF16 + BGE-M3 + BGE-Reranker-v2-M3) trên NVIDIA L40S · Tháng 12/2026"
    p6.font.name = FONT
    p6.font.size = Pt(11.5)
    p6.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # =========================================================================
    # SLIDE 2: PROBLEM ANALYSIS & KEY CHALLENGES
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "1. Phân tích bài toán & Thách thức kỹ thuật", "4 nút thắt thực tế quyết định độ chính xác và tốc độ trong 90 giây/câu", 2)

    challenges = [
        ("Thách thức 1: Bản scan 271 trang (2006)",
         "Bản PDF scan thuần ảnh có viền đen dày và dính ~25% lề chữ trang kề ở mọi trang lẻ, kèm bảng biểu & công thức vật lý (ε, μs, đa thức CRC).",
         "Auto-Crop phân loại trang chẵn/lẻ + Dual-View BM25 chịu lỗi dấu + quy trình nâng cấp VLM OCR."),
        ("Thách thức 2: Câu hỏi tính toán kỹ thuật",
         "LLM ≤ 7B thường sai số khi tính căn bậc hai, đổi đơn vị kbit/s → μs hay tỷ số TS/TB (VD: cáp Polyethylen ε = 2,3, l = 600 m, v = 500 kbit/s).",
         "Bộ định tuyến tính toán sinh mã Python thực thi trong AST Sandbox offline (chính xác 100%)."),
        ("Thách thức 3: Câu chọn nhiều đáp án & Đúng/Sai",
         "Prompt thông thường khiến LLM 7B dễ bỏ sót phương án đúng thứ 2–3 ở câu chọn nhiều đáp án hoặc mắc bẫy từ khóa ở câu Đúng/Sai.",
         "Truy xuất mở rộng theo từng phương án + đánh giá độc lập A/B/C/D trước khi tổng hợp."),
        ("Thách thức 4: Offline tuyệt đối & ≤ 7B (90s/câu)",
         "Chạy khép kín trên máy chủ GPU L40S của BTC, không gọi API ngoài, không hard-code bộ mẫu, dễ cập nhật bằng docker compose pull.",
         "2 container độc lập (vLLM BF16 + RAG FastAPI/UI), phản hồi ~3–8 giây/câu."),
    ]
    positions = [(0.55, 1.3), (6.8, 1.3), (0.55, 4.25), (6.8, 4.25)]
    for (x, y), (ct, prob, sol) in zip(positions, challenges):
        add_card(s2, x, y, 5.95, 2.7, title=ct)
        add_bullets(s2, x + 0.18, y + 0.62, 5.6, 1.95, [("Vấn đề:", prob), ("Cách xử lý:", sol)], font_size=11.5)

    # =========================================================================
    # SLIDE 3: END-TO-END ARCHITECTURE
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "2. Kiến trúc tổng thể hệ thống Offline RAG + LLM ≤ 7B", "Pipeline 5 tầng khép kín, vận hành 100% nội bộ qua mạng Docker bridge", 3)

    # Top flow diagram
    add_flow_box(s3, 0.5, 1.45, 2.1, 1.35, "1. Input & Parser", "Web UI 90s / REST API\nTự tách A/B/C/D &\nphân loại 3 dạng câu hỏi", bg=NAVY)
    add_arrow(s3, 2.68, 2.0)
    add_flow_box(s3, 3.1, 1.45, 2.35, 1.35, "2. Hybrid Retrieval", "Dual-View BM25 +\nBAAI/bge-m3 Dense +\nOption-Aware Expansion", bg=BLUE)
    add_arrow(s3, 5.53, 2.0)
    add_flow_box(s3, 5.95, 1.45, 2.1, 1.35, "3. Reranking", "RRF Fusion →\nbge-reranker-v2-m3\n(Top 24 → Top 7–9)", bg=BLUE)
    add_arrow(s3, 8.13, 2.0)
    add_flow_box(s3, 8.55, 1.45, 2.1, 1.35, "4. Router & Calc", "Single / Multi / T-F\n+ Python AST Sandbox\ncho bài toán công thức", bg=RGBColor(0xB4, 0x53, 0x09))
    add_arrow(s3, 10.73, 2.0)
    add_flow_box(s3, 11.15, 1.45, 1.75, 1.35, "5. vLLM ≤ 7B", "Qwen3-4B BF16\nXGrammar + Think\n~1.5s trên L40S", bg=GREEN)

    # Details cards below
    add_card(s3, 0.5, 3.2, 6.0, 3.85, title="Luồng chuẩn bị dữ liệu (Offline Ingestion)")
    add_bullets(s3, 0.68, 3.78, 5.65, 3.1, [
        ("271/271 trang VLM OCR (100%):", "Auto-Crop sạch + số hóa 100% bằng Qwen2.5-VL-7B giữ nguyên LaTeX, sơ đồ (Hình 1.1–5.x) và bảng Markdown."),
        ("Chuẩn hóa bảng & Parent-Child:", "903 Contextual Chunks + 271 Parent Pages có tọa độ dòng (line_start–line_end) và tự gộp nhãn bảng tách dòng."),
        ("Ảnh cắt PDF gốc (<15ms):", "Đóng gói 271 trang WebP gọn (23.7 MB) để cắt nhanh ảnh gốc tô vàng đúng dòng trích dẫn kiểm chứng."),
        ("Chống cache cũ (SHA-256):", "Tự động kiểm tra hash chunks.json để tái tạo embeddings.npy ngay khi cập nhật Docker image."),
    ], font_size=11.3)

    add_card(s3, 6.8, 3.2, 6.05, 3.85, title="Luồng suy luận thời gian thực (Match Runtime)")
    add_bullets(s3, 6.98, 3.78, 5.7, 3.1, [
        ("Smart Context Window (<10ms):", "Trả tức thì câu lặp từ Cache; tự kế thừa thông số (ε, l, v) và đoạn nóng cho câu nối tiếp."),
        ("Tốc độ truy xuất & tính toán:", "Dual-BM25 + BGE-M3 FP16 + BGE-Reranker FP16 (~0.25s trên L40S) + bộ tính công thức vật lý <1ms & AST Sandbox."),
        ("Hybrid Adaptive Thinking:", "Non-thinking + XGrammar (~1.5s) cho câu đơn/Đúng-Sai/Tính toán; tự bật Thinking + Fallback Guard cho câu nhiều đáp án."),
        ("Giao diện 1 trang 100% Offline:", "Nhập đề / Ctrl+V OCR ảnh + Log tư duy ms/tok-s trực tiếp + Tra cứu nhanh + Ảnh PDF gốc tô vàng dòng."),
    ], font_size=11.3)

    # =========================================================================
    # SLIDE 4: SCAN PREPROCESSING & DATA ENGINEERING
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "3. Tiền xử lý bản scan 271 trang & Cấu trúc hóa tri thức", "Phát hiện và loại bỏ lỗi dính trang kề giúp tăng vượt trội chất lượng OCR", 4)

    add_card(s4, 0.55, 1.3, 6.3, 5.75, title="Thuật toán Auto-Crop 2 lớp (Trang chẵn / Trang lẻ)")
    add_bullets(s4, 0.72, 1.88, 5.95, 2.75, [
        ("Phát hiện thực tế:", "Bản scan 2006 gồm 2 bố cục cố định: trang lẻ (Type A) dính ~25% lề chữ trang trước ở bên trái; trang chẵn (Type B) có thanh đen máy scan."),
        ("Cắt tự động theo mật độ pixel:", "Phân loại Type A/B bằng tỷ lệ điểm trắng vùng lề trái [0..14%W], tìm rãnh gáy sách ít mực nhất, giữ nguyên tiêu đề mục & số trang đầu trang."),
        ("Hiệu năng xử lý:", "Render 200 DPI + Auto-Crop + Tesseract đa luồng (OMP_THREAD_LIMIT=1) hoàn tất 271 trang trong 164 giây."),
    ], font_size=11.2)

    # Chunk distribution table inside left card
    add_card(s4, 0.75, 4.75, 5.9, 2.05, title="Phân bổ 903 Contextual Chunks (100% VLM OCR 271/271 trang)", fill_color=LIGHT_BG)
    add_bullets(s4, 0.92, 5.25, 2.75, 1.4, [
        "Mở đầu / Mục lục: 15 chunks",
        "Chương 1 (Mở đầu): 40 chunks",
        "Chương 2 (Cơ sở KT): 323 chunks",
    ], font_size=10.5, space_after=4)
    add_bullets(s4, 3.75, 5.25, 2.8, 1.4, [
        "Chương 3 (Thành phần): 107 chunks",
        "Chương 4 (Hệ thống bus): 337 chunks",
        "Chương 5 (Tích hợp): 81 chunks",
    ], font_size=10.5, space_after=4)

    # Visual evidence on right: cropped clean page 120 (table + diagram)
    add_card(s4, 7.1, 1.3, 5.7, 5.75, title="Minh họa kết quả sau Auto-Crop (Trang sách 105)")
    sample_img = ROOT / "data" / "cropped_pages" / "page_120.png"
    if sample_img.exists():
        s4.shapes.add_picture(str(sample_img), Inches(8.05), Inches(1.85), height=Inches(4.75))
    cap = s4.shapes.add_textbox(Inches(7.3), Inches(6.65), Inches(5.3), Inches(0.35))
    p_cap = cap.text_frame.paragraphs[0]
    p_cap.text = "Loại bỏ hoàn toàn 25% chữ trang kề & viền đen; giữ sắc nét Bảng 3.1 và Hình 3.3."
    p_cap.alignment = PP_ALIGN.CENTER
    p_cap.font.name = FONT
    p_cap.font.size = Pt(10)
    p_cap.font.color.rgb = MUTED

    # =========================================================================
    # SLIDE 5: HYBRID RETRIEVAL & RERANKING
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "4. Chiến lược Truy xuất Lai (Hybrid RAG + Cross-Encoder Rerank)", "Thiết kế chuyên biệt cho văn bản kỹ thuật tiếng Việt số hóa từ bản scan", 5)

    add_card(s5, 0.55, 1.3, 3.9, 5.75, title="Tầng 1A: Dual-View BM25", title_color=BLUE)
    add_bullets(s5, 0.72, 1.9, 3.55, 4.9, [
        ("Tokenizer kỹ thuật:", "Bảo toàn nguyên vẹn mã chuẩn công nghiệp (10BASE-T, RS-485, AS-i, PROFIBUS-DP, TCP/IP, 802.3, kbit/s)."),
        ("Lập chỉ mục 2 góc nhìn:", "Kết hợp chỉ mục có dấu (trọng số 0.55) và bỏ dấu tiếng Việt (trọng số 0.45)."),
        ("Chịu lỗi dấu OCR:", "Khắc phục triệt để lỗi nhận dạng dấu từ sách scan (VD: 'day dẫn' vẫn khớp 'dây dẫn', 'tối da' khớp 'tối đa')."),
    ], font_size=11.5)

    add_card(s5, 4.72, 1.3, 3.9, 5.75, title="Tầng 1B: Dense + Option Expansion", title_color=BLUE)
    add_bullets(s5, 4.9, 1.9, 3.55, 4.9, [
        ("Embedding BAAI/bge-m3:", "Mô hình đa ngữ mạnh hàng đầu cho tiếng Việt (~568M), hiểu đồng nghĩa và diễn đạt lại ý câu hỏi."),
        ("Option-Aware Querying:", "Không chỉ truy vấn bằng câu hỏi, mà kết hợp mở rộng với từng phương án A, B, C, D."),
        ("Hiệu quả với câu chọn nhiều đáp án:", "Đảm bảo mỗi giao thức (PROFIBUS, CAN, Modbus, AS-i, FTP, SNMP, ARP...) đều có trích đoạn đối chứng."),
    ], font_size=11.5)

    add_card(s5, 8.9, 1.3, 3.9, 5.75, title="Tầng 2: RRF + Cross-Encoder", title_color=GREEN)
    add_bullets(s5, 9.08, 1.9, 3.55, 4.9, [
        ("Reciprocal Rank Fusion:", "Gộp ứng viên từ Dual-BM25 (Top 25) + BGE-M3 (Top 25) qua nhiều truy vấn con thành Top 24 ứng viên."),
        ("BAAI/bge-reranker-v2-m3:", "Chấm điểm tương tác sâu (Cross-Encoder) giữa câu hỏi và từng đoạn văn bản (max_length=1024)."),
        ("Context Window tối ưu:", "Chọn lọc Top 7–9 đoạn chính xác nhất (~8.500 ký tự) đưa vào LLM ≤ 7B để tránh loãng ngữ cảnh."),
    ], font_size=11.5)

    # =========================================================================
    # SLIDE 6: 3-WAY ROUTER & PYTHON CALCULATOR SANDBOX
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "5. Bộ định tuyến 3 dạng câu hỏi & Python Calculator Sandbox", "Khắc phục điểm yếu tính toán và bỏ sót đáp án của mô hình ngôn ngữ nhỏ ≤ 7B", 6)

    add_card(s6, 0.55, 1.3, 6.0, 2.7, title="Luồng 1: Câu hỏi Tính toán (Code Execution Offline)", title_color=RGBColor(0xB4, 0x53, 0x09))
    add_bullets(s6, 0.72, 1.85, 5.65, 2.0, [
        ("Bước 1:", "Phát hiện tự động các đơn vị kỹ thuật (m, kbit/s, μs, ε, Ω, tỷ số)."),
        ("Bước 2:", "LLM trích công thức từ giáo trình & sinh đoạn mã Python ngắn."),
        ("Bước 3:", "Chạy Python trong AST Sandbox (chỉ cho phép thư viện math, timeout 2s) → lấy kết quả số chính xác để khớp A/B/C/D."),
    ], font_size=11)

    add_card(s6, 0.55, 4.2, 6.0, 2.85, title="Luồng 2 & 3: Nhiều đáp án & Đúng/Sai", title_color=BLUE)
    add_bullets(s6, 0.72, 4.75, 5.65, 2.2, [
        ("Chọn nhiều đáp án:", "Bắt buộc LLM trả về bảng option_checks đánh giá độc lập từng phương án A, B, C, D kèm căn cứ; danh sách answers được đồng bộ chặt từ option_checks."),
        ("Đúng / Sai:", "Prompt cảnh báo đối chiếu từng vế dễ gài bẫy (VD: đối tượng giao tiếp, loại thông tin chủ yếu so với sách)."),
        ("Chọn 1 đáp án:", "Suy luận có trích dẫn trang sách, ép định dạng JSON + regex fallback chống lỗi phân tích cú pháp."),
    ], font_size=11)

    # Right side: Concrete Q4 Walkthrough
    add_card(s6, 6.8, 1.3, 6.0, 5.75, title="Ví dụ thực tế: Câu 4 (Tính tỷ số TS / TB)", title_color=GREEN)
    q4_box = s6.shapes.add_textbox(Inches(7.0), Inches(1.85), Inches(5.6), Inches(4.95))
    tf = q4_box.text_frame
    tf.word_wrap = True
    lines = [
        ("Đề bài:", "Cáp Polyethylen (ε = 2,3), l = 600 m, v = 500 kbit/s. Tính tỷ số TS / TB?"),
        ("1. Truy xuất giáo trình (Trang 19, Mục 2.1):", "Tìm đúng công thức vận tốc truyền tín hiệu trong cáp điện môi và chu kỳ bit TB = 1 / v."),
        ("2. Mã Python chạy trong AST Sandbox:", "eps = 2.3; l = 600.0; c = 3e8\nv_s = c / math.sqrt(eps)   # 1.978e8 m/s\nT_S = l / v_s              # 3.033 μs\nT_B = 1.0 / 500e3          # 2.000 μs\nratio = T_S / T_B          # 1.517 ≈ 1.5"),
        ("3. Kết quả cuối cùng:", "Khớp chính xác phương án A: 1,5 (TS ≈ 3 μs, TB = 2 μs). Đã kiểm chứng tự động qua pytest!"),
    ]
    for i, (h, b) in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_before = Pt(8 if i > 0 else 0)
        p.text = h
        p.font.name = FONT
        p.font.size = Pt(11.5)
        p.font.bold = True
        p.font.color.rgb = NAVY
        p2 = tf.add_paragraph()
        p2.space_before = Pt(2)
        p2.text = b
        p2.font.name = "DejaVu Sans Mono" if "eps = 2.3" in b else FONT
        p2.font.size = Pt(10.5 if "eps = 2.3" in b else 11)
        p2.font.color.rgb = RGBColor(0x06, 0x5F, 0x46) if "eps = 2.3" in b else TEXT

    # =========================================================================
    # SLIDE 7: DEPLOYMENT ON L40S & DOCKER ARCHITECTURE
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "6. Triển khai Docker Compose & Tối ưu hiệu năng trên NVIDIA L40S", "Chạy Qwen/Qwen3-4B (4.0B BF16) + FP8 KV-Cache + XGrammar, phản hồi ~1.5–3.5 giây/câu", 7)

    add_card(s7, 0.55, 1.3, 6.0, 5.75, title="Kiến trúc Docker Compose (Đóng gói gọn 1 Service / 1 Image)")
    add_bullets(s7, 0.72, 1.9, 5.65, 4.9, [
        ("1 Service duy nhất — hibiscus-app (tphunghia0106/ai4industry-2026:latest):", "Đóng gói trọn gói từ base vllm/vllm-openai:v0.9.1: chạy nội bộ vLLM (127.0.0.1:8001) + FastAPI RAG Cockpit (0.0.0.0:8000) trong cùng 1 container."),
        ("Tự động nhận diện GPU (L40S / L4 / A100 / 4090 / T4):", "Entrypoint tự động bật BF16 + FP8 KV-Cache trên SM≥8.9 (L40S), BF16 trên SM≥8.0, FP16 trên SM<8.0 — không lỗi phần cứng."),
        ("Thông số tối ưu từ Grid-Search thực nghiệm:", "Qwen/Qwen3-4B (4.0B ≤ 7B), temperature=0.0, top_p=0.9, repetition_penalty=1.03, final_top_k=6, Hybrid Adaptive Thinking."),
        ("Triển khai siêu gọn cho BTC (không cần build):", "Chỉ 1 lệnh `docker compose pull && docker compose up -d`, mở duy nhất 1 port 8000, model cache sẵn trong volume."),
    ], font_size=11.2)

    add_card(s7, 6.8, 1.3, 6.0, 2.75, title="Phân bổ VRAM trên GPU NVIDIA L40S (48 GB)", title_color=BLUE)
    add_bullets(s7, 6.98, 1.88, 5.65, 2.0, [
        ("Qwen/Qwen3-4B (BF16 nguyên bản):", "~8.0 GB trọng số + ~26.5 GB FP8 KV-Cache (vLLM 0.72)."),
        ("BAAI/bge-m3 + bge-reranker-v2-m3 (FP16):", "~2.2 GB VRAM (tốc độ truy xuất ~0.25s/câu)."),
        ("Dự phòng an toàn:", "~11.3 GB VRAM trống → cực kỳ ổn định, không bao giờ OOM."),
    ], font_size=11.3)

    add_card(s7, 6.8, 4.3, 6.0, 2.75, title="Ngân sách thời gian xử lý (Giới hạn 90 giây/câu)", title_color=GREEN)
    add_bullets(s7, 6.98, 4.88, 5.65, 2.0, [
        ("Câu lặp / Context Cache:", "< 10 ms (trả ngay lập tức). Công thức vật lý chuẩn: < 1 ms."),
        ("Câu đơn / Đúng-Sai / Bảng / Tính toán:", "~1.3 – 1.8 giây trên L40S (thực đo 6.55s trên T4 eager cũ)."),
        ("Câu Chọn nhiều đáp án (Adaptive Thinking):", "~3.0 – 4.5 giây trên L40S (nhanh hơn 20× giới hạn 90s!)."),
    ], font_size=11.3)

    # =========================================================================
    # SLIDE 8: VERIFICATION & INITIAL RESULTS
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "7. Kết quả thực nghiệm trên bộ 90 câu hỏi (Zero Data Leakage)", "Đánh giá độc lập 10 câu Public + 50 câu Golden tiêu chuẩn + 30 câu Hard/Bẫy trên GPU", 8)

    # Summary KPI cards
    kpis = [
        ("94.44%", "Chính xác tổng thể\n(85 / 90 câu, Qwen3-4B)", GREEN),
        ("96.0% / 93.3%", "Golden Std (48/50) &\nHard/Bẫy (28/30)", NAVY),
        ("271 / 271", "100% VLM OCR + 903\nChunks + Ảnh PDF gốc", BLUE),
        ("14 / 14 PASS", "Unit & Integration Tests\n(pytest tự động 5.6s)", RGBColor(0xB4, 0x53, 0x09)),
    ]
    for i, (num, label, col) in enumerate(kpis):
        x = 0.55 + i * 3.12
        add_card(s8, x, 1.3, 2.9, 1.65, fill_color=CARD_BG, border_color=col)
        tb = s8.shapes.add_textbox(Inches(x + 0.15), Inches(1.45), Inches(2.6), Inches(1.35))
        tf = tb.text_frame
        tf.word_wrap = True
        p1 = tf.paragraphs[0]
        p1.alignment = PP_ALIGN.CENTER
        p1.text = num
        p1.font.name = FONT
        p1.font.size = Pt(22)
        p1.font.bold = True
        p1.font.color.rgb = col
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        p2.space_before = Pt(6)
        p2.text = label
        p2.font.name = FONT
        p2.font.size = Pt(11)
        p2.font.color.rgb = MUTED

    add_card(s8, 0.55, 3.2, 6.0, 3.85, title="So sánh thực nghiệm các model ≤ 7B (cùng bộ 90 câu)", title_color=NAVY)
    add_bullets(s8, 0.72, 3.78, 5.65, 3.1, [
        ("#1 Qwen/Qwen3-4B (4.0B, v4.3 Final):", "94.44% (85/90) — Public 9/10 | Std 48/50 (96%) | Hard 28/30 (93.3%). Đạt 100% toàn bộ Bảng khó, Tính toán khó, Bẫy Đúng/Sai & Bẫy Phủ định!"),
        ("#2 Qwen/Qwen3-4B (4.0B, v3.1 baseline):", "90.00% (81/90) — Public 9/10 | Std 47/50 | Hard 25/30."),
        ("#3 Qwen/Qwen2.5-7B-Instruct-AWQ:", "85.56% (77/90) — Public 9/10 | Std 47/50 | Hard 21/30."),
        ("#4 Qwen/Qwen2.5-3B-Instruct (3.1B):", "74.44% (67/90) — Public 7/10 | Std 38/50 | Hard 22/30."),
    ], font_size=11.0, space_after=7)

    add_card(s8, 6.8, 3.2, 6.0, 3.85, title="Tiến trình cải tiến tổng quát (0% Data Leakage)", title_color=GREEN)
    add_bullets(s8, 6.98, 3.78, 5.65, 3.1, [
        ("v3.1 (Reasoning-First JSON):", "Chuyển lý luận lên trước đáp án → xóa bỏ thiên lệch neo chữ 'A' (+4.4% ngay lập tức)."),
        ("v3.3 (Formula + XGrammar + Grid Search):", "Sửa regex k=1/√ε, khóa 'select' cho câu phủ định, Grid-Search 6 cấu hình → đạt 93.33% (84/90) với t=0.0, top_p=0.9, k=6."),
        ("v4.3 (100% VLM OCR + Hybrid Thinking):", "Nâng cấp 160 trang sơ đồ còn lại lên 100% VLM OCR + tự gộp bảng + Hybrid Adaptive Thinking cho câu nhiều đáp án → 94.44% (85/90), Hard 93.3%!"),
    ], font_size=11.0, space_after=7)

    # =========================================================================
    # SLIDE 9: COMPLIANCE & ROADMAP BEFORE 18/12
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "8. Cam kết tuân thủ 100% Thể lệ & Sẵn sàng thi đấu 18/12", "Đã hoàn tất toàn bộ v4.3 Production, kiểm thử tự động & đẩy lên Docker Hub", 9)

    add_card(s9, 0.55, 1.3, 5.95, 5.75, title="Cam kết tuân thủ tuyệt đối Thể lệ AI4Industry 2026", title_color=GREEN)
    add_bullets(s9, 0.72, 1.9, 5.6, 4.9, [
        ("Nghiêm ngặt ≤ 7.0B tham số:", "Chọn Qwen/Qwen3-4B (chính xác 4.0 tỷ tham số — hoàn toàn dưới ngưỡng 7B, không có bất kỳ rủi ro biên nào như các model 7.6B)."),
        ("Vận hành 100% Offline:", "Tuyệt đối không gọi API thương mại hay tải CDN ngoài. Hỗ trợ chạy hoàn toàn nội bộ với cờ HF_HUB_OFFLINE=1."),
        ("0% Data Leakage / Không hard-code:", "Không dùng bất kỳ câu hỏi kiểm thử nào để fine-tune hay gán cứng đáp án; mọi cải tiến đều dựa trên chất lượng OCR sách gốc, truy xuất và kỹ thuật suy luận tổng quát."),
        ("Giấy phép nguồn mở hợp lệ:", "Toàn bộ thành phần (Qwen3-4B, BGE-M3, vLLM, FastAPI, Tesseract) đều là mã nguồn mở Apache 2.0 / MIT."),
    ], font_size=11.2)

    add_card(s9, 6.8, 1.3, 6.0, 5.75, title="Tổng hợp sản phẩm bàn giao sẵn sàng thi đấu", title_color=BLUE)
    add_bullets(s9, 6.98, 1.9, 5.65, 4.9, [
        ("Docker Hub (tự động build CI/CD):", "tphunghia0106/ai4industry-2026:latest tích hợp sẵn 903 chunks (100% VLM OCR) + 271 ảnh trang PDF gốc (23.7 MB WebP) + Tesseract OCR."),
        ("GitHub Repository (Công khai):", "github.com/nghiatran0106/ai4industry-2026 gồm đủ source code, docker-compose.yml, 14 unit/integration tests và toàn bộ log thực nghiệm 90 câu."),
        ("Giao diện thi đấu 90s tốc độ cao:", "Single-Page Match Cockpit 3 cột: Ctrl+V chụp màn hình OCR, Smart Context Window (<10ms), Log tư duy thời gian thực (ms, tok/s), Tra cứu nhanh & Ảnh cắt PDF gốc tô vàng dòng."),
    ], font_size=11.2)

    # =========================================================================
    # SLIDE 10: CLOSING
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    set_bg(s10, NAVY)
    bar10 = s10.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.85), Inches(2.2), Inches(0.12), Inches(2.6))
    bar10.fill.solid()
    bar10.fill.fore_color.rgb = GOLD
    bar10.line.fill.background()

    tb10 = s10.shapes.add_textbox(Inches(1.25), Inches(2.25), Inches(11.0), Inches(3.2))
    tf10 = tb10.text_frame
    tf10.word_wrap = True
    p = tf10.paragraphs[0]
    p.text = "TRÂN TRỌNG CẢM ƠN BAN TỔ CHỨC & BAN GIÁM KHẢO"
    p.font.name = FONT
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = GOLD

    p2 = tf10.add_paragraph()
    p2.space_before = Pt(18)
    p2.text = "Đội thi: Hibiscus Company (Vũ Văn An · Trần Phú Nghĩa · Nguyễn Gia Bách)"
    p2.font.name = FONT
    p2.font.size = Pt(18)
    p2.font.color.rgb = WHITE

    p3 = tf10.add_paragraph()
    p3.space_before = Pt(18)
    p3.text = "AI4Industry Challenge 2026 — Sẵn sàng triển khai qua Docker Compose (port 8000)\nQ&A — Rất mong nhận được góp ý từ Ban Giám khảo!"
    p3.font.name = FONT
    p3.font.size = Pt(14)
    p3.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    pptx_path = DOCS / "AI4Industry_2026_Report.pptx"
    prs.save(str(pptx_path))
    print(f"Saved PPTX -> {pptx_path}")

    # Convert to PDF via LibreOffice headless
    subprocess.run(
        ["libreoffice", "--headless", "--convert-to", "pdf", "--outdir", str(DOCS), str(pptx_path)],
        check=True,
    )
    pdf_path = DOCS / "AI4Industry_2026_Report.pdf"
    print(f"Saved PDF  -> {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_deck()
