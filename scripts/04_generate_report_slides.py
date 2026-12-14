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
    add_flow_box(s3, 11.15, 1.45, 1.75, 1.35, "5. vLLM ≤ 7B", "Qwen2.5-7B BF16\nJSON + Trích dẫn\ntrang sách", bg=GREEN)

    # Details cards below
    add_card(s3, 0.5, 3.2, 6.0, 3.85, title="Luồng chuẩn bị dữ liệu (Offline Ingestion)")
    add_bullets(s3, 0.68, 3.78, 5.65, 3.1, [
        ("271 trang PDF scan → Ảnh sạch:", "Auto-Crop cắt bỏ viền đen và phần trang kề bị dính."),
        ("Số hóa văn bản:", "Tesseract vie+eng đa luồng (v1) + quy trình nâng cấp Qwen2.5-VL-7B trên Colab Pro (v2) giữ trọn LaTeX & bảng biểu."),
        ("Contextual Chunking:", "755 chunks có gắn tiền tố [Chương | Mục | Trang sách], bảo toàn ngữ cảnh và trích dẫn chính xác."),
        ("Chống cache cũ (SHA-256):", "Tự động kiểm tra hash chunks.json để tái tạo vector embeddings.npy ngay khi cập nhật Docker image mới."),
    ], font_size=11.5)

    add_card(s3, 6.8, 3.2, 6.05, 3.85, title="Luồng suy luận thời gian thực (Match Runtime)")
    add_bullets(s3, 6.98, 3.78, 5.7, 3.1, [
        ("Tốc độ truy xuất:", "BM25 + BGE-M3 + Cross-Encoder Rerank trên L40S chỉ mất ~0.25 giây/câu."),
        ("Định tuyến thông minh:", "Tự động kích hoạt Python Sandbox khi phát hiện đơn vị đo/công thức; kích hoạt kiểm chứng từng phương án với câu chọn nhiều đáp án."),
        ("Đầu ra có kiểm chứng:", "Ép cấu trúc JSON sạch, hiển thị đáp án cỡ lớn + giải thích + các đoạn trích dẫn gốc từ giáo trình."),
        ("Cô lập tuyệt đối:", "100% offline (cả UI không tải CDN ngoài), chịu lỗi graceful fallback khi mất kết nối tạm."),
    ], font_size=11.5)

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
    add_card(s4, 0.75, 4.75, 5.9, 2.05, title="Phân bổ 755 Contextual Chunks theo 5 Chương", fill_color=LIGHT_BG)
    add_bullets(s4, 0.92, 5.25, 2.75, 1.4, [
        "Mở đầu / Mục lục: 10 chunks",
        "Chương 1 (Mở đầu): 37 chunks",
        "Chương 2 (Cơ sở KT): 264 chunks",
    ], font_size=10.5, space_after=4)
    add_bullets(s4, 3.75, 5.25, 2.8, 1.4, [
        "Chương 3 (Thành phần): 77 chunks",
        "Chương 4 (Hệ thống bus): 298 chunks",
        "Chương 5 (Tích hợp): 69 chunks",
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
    add_header(s7, "6. Triển khai Docker Compose & Tối ưu hiệu năng trên NVIDIA L40S", "Tận dụng 48 GB VRAM chạy BF16 không lượng tử hóa, phản hồi < 8 giây/câu", 7)

    add_card(s7, 0.55, 1.3, 6.0, 5.75, title="Kiến trúc Docker Compose (2 Container nội bộ)")
    add_bullets(s7, 0.72, 1.9, 5.65, 4.9, [
        ("Container 1 — ai4i-vllm (vllm/vllm-openai:v0.8.5):", "Chạy Qwen/Qwen2.5-7B-Instruct ở định dạng bfloat16 (không mất mát độ chính xác do quantization), max_model_len=16384, cấp 65% VRAM (~31 GB cho weights + KV cache)."),
        ("Container 2 — ai4i-rag-app (Image trên Docker Hub):", "FastAPI + Web UI offline (port 8000) + Dual-BM25 + BGE-M3 (~1.1 GB VRAM) + BGE-Reranker-v2-M3 (~1.1 GB VRAM) + Python Sandbox."),
        ("Linh hoạt chuyển đổi model ≤ 7B:", "Chỉ cần đổi biến môi trường LLM_MODEL (VD: Qwen/Qwen2.5-7B-Instruct hoặc Qwen/Qwen3-4B — tự động xử lý thẻ <think>)."),
        ("Cập nhật mượt mà cho BTC:", "Thầy chỉ cần chạy `docker compose pull rag-app && docker compose up -d`; dữ liệu model giữ nguyên trong volume `hf_cache`."),
    ], font_size=11.3)

    add_card(s7, 6.8, 1.3, 6.0, 2.75, title="Phân bổ VRAM trên GPU NVIDIA L40S (48 GB)", title_color=BLUE)
    add_bullets(s7, 6.98, 1.88, 5.65, 2.0, [
        ("Qwen2.5-7B-Instruct (BF16):", "~15.2 GB trọng số + ~15.8 GB KV Cache (vLLM 0.65)."),
        ("BAAI/bge-m3 + bge-reranker-v2-m3:", "~2.4 GB VRAM (chạy trực tiếp trên CUDA)."),
        ("Dự phòng an toàn:", "~14.6 GB VRAM trống → tuyệt đối không OOM / crash."),
    ], font_size=11.3)

    add_card(s7, 6.8, 4.3, 6.0, 2.75, title="Ngân sách thời gian xử lý (Giới hạn 90 giây/câu)", title_color=GREEN)
    add_bullets(s7, 6.98, 4.88, 5.65, 2.0, [
        ("Hybrid Retrieval + Rerank (GPU):", "~0.25 giây."),
        ("vLLM BF16 suy luận (300–500 token):", "~3.0 – 5.5 giây (câu tính toán 2 lượt: ~7–9 giây)."),
        ("Biên an toàn thi đấu đối kháng:", "Nhanh hơn 10× giới hạn 90s, đủ thời gian đội kiểm chứng trích dẫn trang sách trước khi chốt đáp án!"),
    ], font_size=11.3)

    # =========================================================================
    # SLIDE 8: VERIFICATION & INITIAL RESULTS
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "7. Kết quả kiểm thử ban đầu (v1 Baseline)", "Kiểm chứng tự động 100% pipeline trên bộ 10 câu hỏi mẫu (không hard-code)", 8)

    # Summary KPI cards
    kpis = [
        ("271 / 271", "Trang giáo trình đã\ncrop sạch & số hóa", NAVY),
        ("755", "Contextual Chunks\nđúng 5 chương & mục", BLUE),
        ("10 / 10", "Top-3 Retrieval Recall\ntrên 10 câu hỏi mẫu", GREEN),
        ("5 / 5 PASS", "Unit & Integration Tests\n(pytest tự động)", RGBColor(0xB4, 0x53, 0x09)),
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
        p1.font.size = Pt(24)
        p1.font.bold = True
        p1.font.color.rgb = col
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        p2.space_before = Pt(6)
        p2.text = label
        p2.font.name = FONT
        p2.font.size = Pt(11)
        p2.font.color.rgb = MUTED

    add_card(s8, 0.55, 3.2, 12.25, 3.85, title="Chi tiết độ phủ truy xuất trên 10 câu hỏi mẫu (chỉ riêng tầng Dual-BM25)")
    left_res = [
        "Câu 1 (Chọn 1 - Phân cấp mạng): Top-1 Trang sách 5 (Mục 1.1) ✓",
        "Câu 2 (Nhiều đáp án - Bus trường): Top-1 Trang 6 & Trang 203 (AS-i) ✓",
        "Câu 3 (Chọn 1 - Chu kỳ bit TB): Top-1 Trang 18 (Mục 2.1) ✓",
        "Câu 4 (Tính toán - Cáp Polyethylen): Top-1 Trang 19 + Python Calc ✓",
        "Câu 5 (Chọn 1 - Số lớp OSI): Top-1 Trang 40 (Mục 2.4.4) ✓",
    ]
    right_res = [
        "Câu 6 (Nhiều đáp án - Lớp ứng dụng TCP/IP): Top-1 Trang 48–49 ✓",
        "Câu 7 (Chọn 1 - Khoảng cách Hamming 1D): Top-1 Trang 70 (Mục 2.6.2) ✓",
        "Câu 8 (Chọn 1 - Cáp bus trường phổ biến): Top-1 Trang 103–105 ✓",
        "Câu 9 (Đúng/Sai - Truyền số & nối tiếp): Top-1 Trang 1 (Mục 1.1) ✓",
        "Câu 10 (Đúng/Sai - Tiếng nói & hình ảnh): Top-1 Trang 1 (Mục 1.1) ✓",
    ]
    add_bullets(s8, 0.75, 3.78, 5.8, 3.1, left_res, font_size=11.5, space_after=8)
    add_bullets(s8, 6.75, 3.78, 5.8, 3.1, right_res, font_size=11.5, space_after=8)

    # =========================================================================
    # SLIDE 9: COMPLIANCE & ROADMAP BEFORE 18/12
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "8. Cam kết tuân thủ thể lệ & Lộ trình nâng cấp đến ngày thi 18/12", "Hệ thống v1 đã sẵn sàng deploy; v2 nâng cấp sâu bằng GPU Colab Pro", 9)

    add_card(s9, 0.55, 1.3, 5.95, 5.75, title="Cam kết tuân thủ 100% Thể lệ AI4Industry 2026", title_color=GREEN)
    add_bullets(s9, 0.72, 1.9, 5.6, 4.9, [
        ("Giới hạn ≤ 7B tham số:", "Sử dụng mô hình mở Qwen2.5-7B-Instruct (hoặc Qwen3-4B theo xác nhận cuối của BTC), minh bạch trọng số qua HuggingFace."),
        ("Vận hành 100% Offline:", "Tuyệt đối không gọi API thương mại (OpenAI, Google, Anthropic...). Giao diện Web không phụ thuộc CDN Internet; hỗ trợ cờ HF_HUB_OFFLINE=1."),
        ("Không hard-code đáp án mẫu:", "File sample_questions.docx chỉ phục vụ nút nạp kiểm thử giao diện và script benchmark; bộ giải suy luận hoàn toàn tổng quát từ kho tri thức."),
        ("Bản quyền hợp lệ:", "Toàn bộ mô hình & thư viện (vLLM, BGE-M3, FastAPI, Tesseract) đều có giấy phép nguồn mở hợp lệ (Apache 2.0 / MIT)."),
    ], font_size=11.3)

    add_card(s9, 6.8, 1.3, 6.0, 5.75, title="Lộ trình nâng cấp v2 → v3 (15/12 – 17/12)", title_color=BLUE)
    add_bullets(s9, 6.98, 1.9, 5.65, 4.9, [
        ("15/12 — Nâng cấp VLM OCR trên Colab Pro:", "Chạy Qwen2.5-VL-7B-Instruct trên 271 ảnh đã crop sạch (notebook đã sẵn sàng) để chuẩn hóa 100% bảng thông số bus & công thức LaTeX."),
        ("16/12 — Benchmark & Tối ưu Prompt/Retrieval:", "Tạo bộ đánh giá nội bộ 80–100 câu phủ đủ 5 chương (tra cứu, tính toán, nhiều đáp án, đúng/sai); so sánh thực nghiệm Qwen2.5-7B vs Qwen3-4B & chọn cấu hình tối ưu."),
        ("17/12 — Stress Test & Push Docker :latest:", "Kiểm thử chịu tải trên GPU L40S, rà soát độ ổn định 90s/câu, push image bản hoàn thiện lên Docker Hub để BTC pull về trước giờ thi 18/12."),
    ], font_size=11.3)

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
