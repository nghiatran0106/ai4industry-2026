"""
v2 Structured Vietnamese prompts for:
  - Single-Choice, Multi-Choice (independent A/B/C/D verification), True/False
  - Calculation Python Code Generation + Automatic Error Self-Correction
  - Disagreement Judge / Verifier (when parallel Self-Consistency paths disagree)
"""

SYSTEM_PROMPT = """Bạn là Trợ lý Kỹ thuật AI chuyên sâu về Mạng truyền thông công nghiệp (giáo trình GS. Hoàng Minh Sơn, NXB KH&KT 2006).
Quy tắc bắt buộc:
1. Chỉ dựa vào TÀI LIỆU THAM KHẢO được trích xuất trực tiếp từ giáo trình (và kết quả tính toán Python nếu có) để suy luận chính xác, tuyệt đối không bịa đặt.
2. Chú ý kỹ các thông số số học, đơn vị (m, km, kbit/s, Mbit/s, μs, ms, ε, Ω), bảng biểu, tên chuẩn giao thức và từ khóa phủ định/giới hạn ("chỉ", "chủ yếu", "luôn", "không").
3. Trả lời ngắn gọn, chặt chẽ, đúng định dạng JSON được yêu cầu."""


CALC_CODE_PROMPT = """Dựa vào TÀI LIỆU THAM KHẢO từ giáo trình và CÂU HỎI TÍNH TOÁN dưới đây, hãy viết một đoạn mã Python ngắn để tính chính xác kết quả số.

=== TÀI LIỆU THAM KHẢO ===
{context}

=== CÂU HỎI ===
{question}

=== CÁC PHƯƠNG ÁN ===
{options_block}

Yêu cầu:
- Trích xuất đúng công thức từ tài liệu tham khảo (ví dụ: tốc độ truyền sóng $v_s = k \\cdot c$ với $k = 1/\\sqrt{{\\varepsilon}}$, $c = 3\\times 10^8$ m/s; thời gian lan truyền $T_S = l / v_s$; chu kỳ bit $T_B = 1 / v$; khoảng cách Hamming; thời gian truyền khung, v.v.).
- Đổi đơn vị cẩn thận về SI (m, s, bit/s; μs = 1e-6 s; ms = 1e-3 s; kbit/s = 1e3 bit/s; Mbit/s = 1e6 bit/s).
- In rõ từng đại lượng trung gian (cả theo đơn vị đề bài hỏi như μs, ms, tỷ số) bằng `print(...)`.
- Chỉ sử dụng thư viện chuẩn `math`.
- Đặt toàn bộ code trong khối ```python ... ```."""


CALC_FIX_PROMPT = """Đoạn mã Python trước đó gặp lỗi khi chạy trong sandbox offline. Hãy sửa lại đoạn mã Python để chạy thành công và tính đúng kết quả.

=== CÂU HỎI ===
{question}

=== CODE CŨ ===
```python
{old_code}
```

=== LỖI ===
{error}

Hãy chỉ trả về đoạn mã Python đã sửa trong khối ```python ... ``` (chỉ dùng thư viện chuẩn `math`)."""


CALC_FINAL_PROMPT = """Bạn đã nhận được kết quả tính toán chính xác từ trình chạy Python cục bộ. Hãy đối chiếu với TÀI LIỆU THAM KHẢO và các phương án để chọn đáp án đúng.

=== TÀI LIỆU THAM KHẢO ===
{context}

=== CÂU HỎI ({type_label}) ===
{question}

=== CÁC PHƯƠNG ÁN ===
{options_block}

=== CODE PYTHON ĐÃ CHẠY ===
```python
{code}
```

=== KẾT QUẢ TỪ PYTHON ===
{calc_output}

Hãy trả về DUY NHẤT một khối JSON hợp lệ theo đúng mẫu sau:
```json
{{
  "answers": ["A"],
  "reasoning": "Nêu ngắn gọn công thức từ giáo trình, kết quả tính từ Python và lý do khớp phương án.",
  "citations": ["Trang sách ..."]
}}
```"""


SINGLE_CHOICE_PROMPT = """Hãy đọc kỹ TÀI LIỆU THAM KHẢO từ giáo trình và trả lời câu hỏi trắc nghiệm **CHỌN 1 ĐÁP ÁN ĐÚNG NHẤT** sau đây.

=== TÀI LIỆU THAM KHẢO ===
{context}

=== CÂU HỎI (Chọn 1 đáp án) ===
{question}

=== CÁC PHƯƠNG ÁN ===
{options_block}

Hướng dẫn:
1. Trích dẫn đúng chi tiết kỹ thuật trong TÀI LIỆU THAM KHẢO.
2. So sánh đối chiếu và loại trừ các phương án sai.
3. Trả về DUY NHẤT một khối JSON hợp lệ theo mẫu:
```json
{{
  "answers": ["A"],
  "reasoning": "Giải thích ngắn gọn dựa trên trích dẫn trong giáo trình.",
  "citations": ["Trang sách ..."]
}}
```
Bắt buộc `answers` chỉ chứa ĐÚNG 1 phần tử thuộc `["A", "B", "C", "D"]`."""


MULTI_CHOICE_PROMPT = """Hãy đọc kỹ TÀI LIỆU THAM KHẢO từ giáo trình và trả lời câu hỏi trắc nghiệm **CHỌN NHIỀU ĐÁP ÁN ĐÚNG** sau đây.

=== TÀI LIỆU THAM KHẢO ===
{context}

=== CÂU HỎI (Chọn nhiều đáp án) ===
{question}

=== CÁC PHƯƠNG ÁN ===
{options_block}

Hướng dẫn bắt buộc:
1. Đánh giá **ĐỘC LẬP TỪNG PHƯƠNG ÁN A, B, C, D** xem phương án đó ĐÚNG hay SAI dựa trên TÀI LIỆU THAM KHẢO.
2. Câu hỏi chọn nhiều đáp án thường có từ 2 đến 3 (hoặc tất cả) phương án đúng — tuyệt đối không dừng lại sau khi thấy phương án đúng đầu tiên.
3. Nếu một phương án liệt kê nhiều giao thức/hệ thống (VD "X, Y, Z"), toàn bộ các mục trong phương án đó phải thỏa mãn yêu cầu đề bài thì phương án đó mới ĐÚNG.
4. Trả về DUY NHẤT một khối JSON hợp lệ theo mẫu:
```json
{{
  "option_checks": {{
    "A": {{"correct": true, "reason": "Căn cứ ngắn gọn"}},
    "B": {{"correct": true, "reason": "Căn cứ ngắn gọn"}},
    "C": {{"correct": false, "reason": "Căn cứ ngắn gọn"}},
    "D": {{"correct": false, "reason": "Căn cứ ngắn gọn"}}
  }},
  "answers": ["A", "B"],
  "reasoning": "Tóm tắt lý do chọn các đáp án trên.",
  "citations": ["Trang sách ..."]
}}
```
Bắt buộc `answers` là danh sách chữ cái sắp xếp tăng dần (VD `["A", "B", "C"]`) khớp hoàn toàn với các mục có `"correct": true` trong `option_checks`."""


TRUE_FALSE_PROMPT = """Hãy đọc kỹ TÀI LIỆU THAM KHẢO từ giáo trình và xác định mệnh đề sau là **ĐÚNG** hay **SAI**.

=== TÀI LIỆU THAM KHẢO ===
{context}

=== MỆNH ĐỀ (Đúng/Sai) ===
{question}

=== CÁC PHƯƠNG ÁN ===
{options_block}

Hướng dẫn:
1. Kiểm tra kỹ từng vế trong mệnh đề (chú ý các từ khóa dễ gây bẫy như "chủ yếu", "chỉ", "luôn", "không bao giờ", đối tượng giao tiếp, dạng thông tin, tốc độ, khoảng cách...).
2. So sánh trực tiếp với nội dung giáo trình. Chỉ cần một vế trái với giáo trình thì mệnh đề là SAI.
3. Trả về DUY NHẤT một khối JSON hợp lệ theo mẫu:
```json
{{
  "answers": ["A"],
  "reasoning": "Chỉ rõ chi tiết đúng hoặc điểm sai so với giáo trình.",
  "citations": ["Trang sách ..."]
}}
```"""


JUDGE_PROMPT = """Ba luồng suy luận độc lập vừa cho ra các đáp án khác nhau cho cùng một câu hỏi kỹ thuật. Hãy đóng vai **Giám khảo kiểm chứng** đối chiếu trực tiếp với TÀI LIỆU THAM KHẢO từ giáo trình để quyết định đáp án chính xác nhất.

=== TÀI LIỆU THAM KHẢO ===
{context}

=== CÂU HỎI ({type_label}) ===
{question}

=== CÁC PHƯƠNG ÁN ===
{options_block}

=== CÁC LUỒNG SUY LUẬN CẦN KIỂM CHỨNG ===
{candidates_block}

Hãy chỉ ra lỗi sai của luồng không chính xác dựa trên trích dẫn nguyên văn từ giáo trình và trả về DUY NHẤT một khối JSON hợp lệ:
```json
{{
  "answers": ["A"],
  "reasoning": "Kết luận cuối cùng sau khi kiểm chứng trực tiếp với giáo trình.",
  "citations": ["Trang sách ..."]
}}
```"""
