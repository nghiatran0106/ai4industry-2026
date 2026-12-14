# AI4Industry Challenge 2026 — Hệ thống RAG + LLM ≤ 7B Offline

Hệ thống trợ lý hỏi–đáp trắc nghiệm kỹ thuật công nghiệp chạy **100% offline** trên hạ tầng GPU tiêu chuẩn (NVIDIA L40S 48GB), tuân thủ chặt chẽ thể lệ cuộc thi **AI4Industry Challenge 2026** (ĐH Công nghiệp Hà Nội).

---

## 1. Điểm nổi bật của kiến trúc

1. **Tiền xử lý ảnh scan chuyên biệt (Auto-Crop Bleed & Scanner Margin Removal):**
   - Phát hiện và khắc phục triệt để lỗi bản scan sách 2006 (*Giáo trình Mạng truyền thông công nghiệp*, Hoàng Minh Sơn — 271 trang): cắt bỏ viền đen và ~25% lề chữ trang kề bị dính vào các trang lẻ trước khi OCR.
   - Đạt phân tách sạch **755 chunks theo đúng cấu trúc 5 chương & mục** (`Chương 1` → `Chương 5`).
   - Hỗ trợ nâng cấp 1-click lên VLM OCR (`Qwen2.5-VL-7B-Instruct` trên Colab Pro) bảo toàn bảng biểu Markdown và công thức LaTeX.

2. **Truy xuất lai 2 tầng chịu lỗi OCR (Dual-View Hybrid Retrieval + Cross-Encoder Reranking):**
   - **Dual-View BM25:** Lập chỉ mục đồng thời dạng có dấu và không dấu tiếng Việt, giữ nguyên mã kỹ thuật (`10BASE-T`, `RS-485`, `PROFIBUS-DP`, `AS-i`, `TCP/IP`, `kbit/s`).
   - **Dense Embedding:** `BAAI/bge-m3` (~568M) với cơ chế tự động kiểm tra SHA-256 của `chunks.json` để cache/tái tạo vector index an toàn khi cập nhật Docker image.
   - **Reciprocal Rank Fusion (RRF)** + **Cross-Encoder Reranker (`BAAI/bge-reranker-v2-m3`)**.
   - **Option-Aware Query Expansion:** Truy vấn mở rộng kết hợp cả đề bài và từng phương án A/B/C/D.

3. **Bộ định tuyến 3 dạng câu hỏi & Máy tính Python Sandbox Offline:**
   - Tự động phân loại: **Chọn 1 đáp án**, **Chọn nhiều đáp án**, **Đúng/Sai**, và phát hiện câu **Tính toán**.
   - **Câu tính toán:** LLM trích công thức từ giáo trình + tham số đề bài → sinh mã Python chạy trong sandbox AST cục bộ (chỉ cho phép thư viện `math`, timeout 2s, không mạng/file) → đối chiếu kết quả số chính xác với đáp án.
   - **Câu chọn nhiều đáp án:** Kiểm chứng độc lập từng phương án A, B, C, D với trích dẫn riêng để tránh bỏ sót đáp án đúng.

4. **Suy luận Offline ≤ 7B hiệu năng cao trên L40S:**
   - Chạy `vLLM` (`bfloat16`, không suy hao lượng tử hóa) với `Qwen/Qwen2.5-7B-Instruct` (có thể chuyển nhanh sang `Qwen/Qwen3-4B` qua biến môi trường `LLM_MODEL`).
   - Thời gian phản hồi dự kiến **3–8 giây/câu** (dư rất nhiều so với giới hạn 90 giây/câu).

5. **Web UI thi đấu đối kháng (100% Offline, không CDN):**
   - Dán nguyên khối câu hỏi + nhấn `Ctrl+Enter` để tự tách phương án, đếm ngược 90 giây, hiển thị đáp án cỡ lớn, bảng kiểm chứng từng phương án, kết quả Python và trích dẫn trang sách gốc.

---

## 2. Cấu trúc thư mục

```text
ai4industry-2026/
├── docker-compose.yml              # File triển khai chính (vLLM + RAG App trên L40S)
├── Dockerfile                      # Image RAG App (PyTorch CUDA + BGE-M3 + FastAPI)
├── requirements.txt
├── src/
│   ├── app.py                      # FastAPI backend (/api/solve, /api/search, /api/health)
│   ├── config.py                   # Cấu hình qua biến môi trường
│   ├── chunking.py                 # Chuẩn hóa cấu trúc 5 chương & contextual chunking
│   ├── retriever.py                # Dual-BM25 + BGE-M3 + RRF + BGE-Reranker-v2-M3
│   ├── solver.py                   # Parser + Router 3 dạng câu hỏi + vLLM client
│   ├── calculator.py               # Python AST sandbox offline cho câu tính toán
│   ├── prompts.py                  # Prompt hệ thống & 4 luồng suy luận có cấu trúc
│   └── static/index.html           # Giao diện thi đấu 100% offline
├── scripts/
│   ├── 01_preprocess_and_ocr.py    # Auto-crop 271 trang scan + Tesseract OCR đa luồng
│   ├── 02_build_index.py           # Tạo data/index/chunks.json (+ optional embeddings)
│   └── 03_benchmark_samples.py     # Benchmark độ chính xác & độ trễ trên vLLM
├── notebooks/
│   └── colab_vlm_ocr_and_eval.ipynb # Nâng cấp VLM OCR & benchmark trên Colab Pro GPU
├── data/
│   ├── index/chunks.json           # Kho tri thức 755 chunks sẵn sàng đóng gói
│   └── sample_questions.docx       # 10 câu hỏi mẫu (chỉ dùng kiểm thử, KHÔNG hard-code)
├── docs/
│   ├── AI4Industry_2026_Report.pdf # Slide báo cáo kỹ thuật (PDF)
│   └── AI4Industry_2026_Report.pptx
└── tests/
    └── test_pipeline.py            # Kiểm thử tự động (pytest)
```

---

## 3. Hướng dẫn triển khai (dành cho BTC & Đội thi)

### A. Triển khai bằng Docker Compose trên máy chủ GPU (L40S)
```bash
docker compose pull
docker compose up -d
```
- Sau khi khởi động, truy cập Web UI tại: `http://<SERVER_IP>:8000`
- Kiểm tra trạng thái hệ thống: `curl http://localhost:8000/api/health`
- Khi đội cập nhật phiên bản mới lên Docker Hub, BTC chỉ cần chạy:
```bash
docker compose pull rag-app && docker compose up -d rag-app
```
- **Chuyển sang chế độ cắt mạng tuyệt đối (sau lần tải weights đầu tiên vào volume `hf_cache`):**
```bash
HF_HUB_OFFLINE=1 docker compose up -d
```

### B. Build & Push Docker Image lên Docker Hub (dành cho Đội thi)
```bash
# 1. Đăng nhập Docker Hub
docker login

# 2. Thay tên tài khoản Docker Hub của bạn trong docker-compose.yml (dòng image:)
#    và build + push image:
docker build -t <DOCKERHUB_USER>/ai4industry-2026:latest .
docker push <DOCKERHUB_USER>/ai4industry-2026:latest
```

### C. Chạy kiểm thử cục bộ (không cần GPU)
```bash
ENABLE_DENSE=0 ENABLE_RERANKER=0 .venv/bin/uvicorn src.app:app --host 0.0.0.0 --port 8000
# Chạy unit test:
.venv/bin/pytest -v tests/test_pipeline.py
```

### D. Lộ trình nâng cấp trên Colab Pro (trước ngày thi 18/12)
1. Nén 271 ảnh đã crop sạch: `zip -r cropped_pages.zip data/cropped_pages` và tải lên Google Drive.
2. Mở `notebooks/colab_vlm_ocr_and_eval.ipynb` trên **Colab Pro (L4/A100)** để chạy `Qwen2.5-VL-7B-Instruct` xuất `book_ocr_vlm.json` (chuẩn 100% bảng biểu & công thức LaTeX).
3. Copy `book_ocr_vlm.json` vào `data/processed/`, chạy `python scripts/02_build_index.py`, build & `docker push` bản `:latest` mới lên Docker Hub.
