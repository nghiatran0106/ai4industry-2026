"""
v3 Ultra-Fast Answer-First Prompts tailored strictly for Industrial Networking MCQ.
Designed to minimize output tokens (45-120 tokens -> ~0.5-1.0s on L40S FP8!) while
maximizing precision across Single-Choice, Multi-Select, True/False, and Calculations.
"""

SYSTEM_PROMPT = """Bạn là AI chuyên gia Mạng truyền thông công nghiệp (giáo trình Hoàng Minh Sơn, 2006).
Chỉ dựa vào TÀI LIỆU được cung cấp (và kết quả Python nếu có). Trả về DUY NHẤT JSON ngắn gọn, đáp án đặt đầu tiên, giải thích tối đa 1-2 câu súc tích."""


CALC_CODE_PROMPT = """Trích công thức từ TÀI LIỆU và viết mã Python cực ngắn (chỉ dùng `math`) để tính đáp số.
TÀI LIỆU:
{context}

CÂU HỎI: {question}
PHƯƠNG ÁN:
{options_block}

Đổi đơn vị về SI (c=3e8, k=1/sqrt(eps), kbit/s=1e3, Mbit/s=1e6, μs=1e-6). In kết quả bằng `print(...)` trong khối ```python ... ```."""


CALC_FIX_PROMPT = """Sửa lỗi đoạn mã Python sau (chỉ dùng `math`), trả về khối ```python ... ```:
CÂU HỎI: {question}
CODE:
```python
{old_code}
```
LỖI: {error}"""


CALC_FINAL_PROMPT = """Dựa vào kết quả Python và TÀI LIỆU, chọn đáp án đúng cho câu ({type_label}).
TÀI LIỆU:
{context}

CÂU HỎI: {question}
PHƯƠNG ÁN:
{options_block}

PYTHON OUTPUT:
{calc_output}

Trả về DUY NHẤT 1 JSON ngắn gọn:
```json
{{"answers": ["A"], "reasoning": "Công thức & kết quả ngắn gọn", "citations": ["Trang ..."]}}
```"""


SINGLE_CHOICE_PROMPT = """Chọn ĐÚNG 1 đáp án dựa trực tiếp vào TÀI LIỆU.
TÀI LIỆU:
{context}

CÂU HỎI: {question}
PHƯƠNG ÁN:
{options_block}

Trả về DUY NHẤT 1 JSON ngắn gọn (tối đa 2 câu giải thích):
```json
{{"answers": ["A"], "reasoning": "Căn cứ ngắn từ sách", "citations": ["Trang ..."]}}
```"""


MULTI_CHOICE_PROMPT = """Câu hỏi CHỌN NHIỀU ĐÁP ÁN (thường có 2-3 đáp án đúng). Kiểm tra độc lập từng phương án A, B, C, D dựa vào TÀI LIỆU; cả phương án phải đúng toàn bộ các mục liệt kê.
TÀI LIỆU:
{context}

CÂU HỎI: {question}
PHƯƠNG ÁN:
{options_block}

Trả về DUY NHẤT 1 JSON ngắn gọn:
```json
{{"answers": ["A", "B"], "option_checks": {{"A": {{"correct": true, "reason": "ngắn"}}, "B": {{"correct": true, "reason": "ngắn"}}, "C": {{"correct": false, "reason": "ngắn"}}, "D": {{"correct": false, "reason": "ngắn"}}}}, "reasoning": "Tóm tắt ngắn", "citations": ["Trang ..."]}}
```"""


TRUE_FALSE_PROMPT = """Xác định mệnh đề ĐÚNG hay SAI dựa vào TÀI LIỆU (chú ý từ bẫy: chủ yếu, chỉ, luôn, không).
TÀI LIỆU:
{context}

MỆNH ĐỀ: {question}
PHƯƠNG ÁN:
{options_block}

Trả về DUY NHẤT 1 JSON ngắn gọn:
```json
{{"answers": ["A"], "reasoning": "Chỉ rõ điểm đúng/sai so với sách", "citations": ["Trang ..."]}}
```"""


JUDGE_PROMPT = """Các luồng suy luận cho đáp án khác nhau. Đối chiếu trực tiếp TÀI LIỆU để chọn đáp án đúng nhất ({type_label}).
TÀI LIỆU:
{context}

CÂU HỎI: {question}
PHƯƠNG ÁN:
{options_block}

ỨNG VIÊN:
{candidates_block}

Trả về DUY NHẤT 1 JSON ngắn gọn:
```json
{{"answers": ["A"], "reasoning": "Lý do chốt theo sách", "citations": ["Trang ..."]}}
```"""
