"""
v3.1 Reasoning-First Ultra-Fast Prompts tailored strictly for Industrial Networking MCQ.
Key design principles (zero data leakage, purely generalizable):
  1. Reasoning-First / Option-Check-First JSON ordering: eliminates autoregressive 'A' anchoring
     bias on calculations, negation traps, hard tables, and multi-select with ZERO extra tokens!
  2. Neutral placeholders (never literal ["A"] or ["A", "B"]) so the model never copies template letters.
  3. Concise 1-2 sentence verification keeps output compact (~65-110 tokens -> 0.6-1.2s on L40S FP8).
"""

SYSTEM_PROMPT = """Bạn là AI chuyên gia Mạng truyền thông công nghiệp (giáo trình Hoàng Minh Sơn, 2006).
Chỉ dựa vào TÀI LIỆU được cung cấp (và PYTHON OUTPUT nếu có). Trả về DUY NHẤT 1 khối JSON hợp lệ (không dùng dấu gạch chéo ngược \\ LaTeX trong chuỗi JSON). Luôn suy luận ngắn gọn 1-2 câu TRƯỚC khi chốt trường "answers"."""


CALC_CODE_PROMPT = """Trích công thức từ TÀI LIỆU và viết mã Python cực ngắn (chỉ dùng `math`) để tính đáp số chính xác cho bài toán.
TÀI LIỆU:
{context}

CÂU HỎI: {question}
PHƯƠNG ÁN:
{options_block}

Chú ý đổi đơn vị về SI (c=3e8, k=1/sqrt(eps), kbit/s=1e3, Mbit/s=1e6, us=1e-6, ms=1e-3). Với điện trở mạch vòng 2 dây (loop) cần nhân 2 nếu đề hỏi điện trở mạch vòng/2 dây. In kết quả bằng `print(...)` trong khối ```python ... ```."""


CALC_FIX_PROMPT = """Sửa lỗi đoạn mã Python sau (chỉ dùng `math`), trả về khối ```python ... ```:
CÂU HỎI: {question}
CODE:
```python
{old_code}
```
LỖI: {error}"""


CALC_FINAL_PROMPT = """So sánh trực tiếp kết quả tính trong PYTHON OUTPUT với từng phương án A, B, C, D để chọn đáp án đúng cho câu ({type_label}).
TÀI LIỆU:
{context}

CÂU HỎI: {question}
PHƯƠNG ÁN:
{options_block}

PYTHON OUTPUT:
{calc_output}

Hãy nêu ngắn gọn số liệu tính được và phương án khớp nhất trong "reasoning", sau đó mới chốt chữ cái đúng trong "answers". Trả về DUY NHẤT JSON:
```json
{{"reasoning": "Nêu phép tính, giá trị thu được và phương án khớp", "answers": ["<chữ cái đúng>"], "citations": ["Trang ..."]}}
```"""


SINGLE_CHOICE_PROMPT = """Chọn ĐÚNG 1 đáp án dựa trực tiếp vào TÀI LIỆU.
Lưu ý quan trọng:
- Nếu câu hỏi có từ phủ định ("KHÔNG", "SAI", "ngoại trừ", "không phải"), kiểm tra cả 4 phương án A, B, C, D và chọn DUY NHẤT phương án mâu thuẫn với TÀI LIỆU.
- Với câu tra bảng/thông số, đối chiếu chính xác tên chuẩn và dò thẳng đúng cột tham số (dòng điện, tốc độ, kiểu nguồn) xuống đúng hàng kết quả trong TÀI LIỆU.

TÀI LIỆU:
{context}

CÂU HỎI: {question}
PHƯƠNG ÁN:
{options_block}

Hãy đối chiếu ngắn gọn trong "reasoning" (1-2 câu) TRƯỚC, rồi mới ghi chữ cái đúng duy nhất vào "answers". Trả về DUY NHẤT JSON:
```json
{{"reasoning": "Đối chiếu ngắn với tài liệu để xác định chữ cái đúng", "answers": ["<A|B|C|D>"], "citations": ["Trang ..."]}}
```"""


MULTI_CHOICE_PROMPT = """Câu hỏi CHỌN NHIỀU ĐÁP ÁN (có thể có 2, 3 hoặc 4 đáp án đúng). Trả lời hoàn toàn bằng TIẾNG VIỆT.
Quy tắc bắt buộc:
- Kiểm tra ĐỘC LẬP từng phương án A, B, C, D trong "option_checks" TRƯỚC khi điền "answers" (giải thích mỗi phương án cực ngắn ≤ 10 từ).
- Trường `"select": true/false` nghĩa là **CÓ CHỌN phương án đó làm đáp án cho câu hỏi hay không**:
  + Nếu đề là câu PHỦ ĐỊNH ("KHÔNG thuộc", "KHÔNG phải", "SAI", "ngoại trừ"): phương án nào KHÔNG thuộc / SAI so với tài liệu thì đánh `"select": true`; phương án nào CÓ thuộc / ĐÚNG thì đánh `"select": false`.
  + Nếu đề là câu KHẲNG ĐỊNH liệt kê nhiều mục/giao thức trong một phương án: CHỈ đánh `"select": true` khi TẤT CẢ các mục trong phương án đó đều đáp ứng yêu cầu đề bài; lẫn dù chỉ 1 mục sai/khác nhóm thì `"select": false`.
- Trường "answers" PHẢI chứa ĐẦY ĐỦ tất cả các chữ cái có `"select": true` trong "option_checks".

TÀI LIỆU:
{context}

CÂU HỎI: {question}
PHƯƠNG ÁN:
{options_block}

Trả về DUY NHẤT JSON đúng thứ tự khóa sau:
```json
{{"option_checks": {{"A": {{"select": true/false, "reason": "ngắn"}}, "B": {{"select": true/false, "reason": "ngắn"}}, "C": {{"select": true/false, "reason": "ngắn"}}, "D": {{"select": true/false, "reason": "ngắn"}}}}, "answers": ["<tất cả chữ cái có select=true>"], "reasoning": "Tóm tắt ngắn", "citations": ["Trang ..."]}}
```"""


TRUE_FALSE_PROMPT = """Xác định mệnh đề ĐÚNG hay SAI dựa trực tiếp vào TÀI LIỆU. Trả lời hoàn toàn bằng TIẾNG VIỆT (tối đa 2 câu ngắn).
Quy tắc soi bẫy bắt buộc:
- Kiểm tra chính xác TỪNG ký hiệu/đại lượng vật lý và TỪNG vế của mệnh đề (ví dụ không nhầm lẫn đại lượng này với đại lượng khác trong công thức, chú ý từ khóa tuyệt đối: chỉ, luôn, không, đồng thời, ngược lại, sai số liệu, nhầm lớp OSI).
- Chỉ cần 1 vế hoặc 1 chi tiết sai/đánh tráo so với TÀI LIỆU → kết luận SAI và chọn chữ cái tương ứng với "Sai" (thường là B); chỉ chọn "Đúng" (thường là A) khi TOÀN BỘ mệnh đề đúng.
TÀI LIỆU:
{context}

MỆNH ĐỀ: {question}
PHƯƠNG ÁN:
{options_block}

Hãy so sánh mệnh đề với nguyên văn TÀI LIỆU trong "reasoning" TRƯỚC, rồi mới chọn chữ cái tương ứng với Đúng hoặc Sai trong "answers". Trả về DUY NHẤT JSON:
```json
{{"reasoning": "Chỉ rõ chi tiết khớp hoặc mâu thuẫn với sách", "answers": ["<A|B>"], "citations": ["Trang ..."]}}
```"""


JUDGE_PROMPT = """Các luồng suy luận cho đáp án khác nhau. Đối chiếu trực tiếp TÀI LIỆU để quyết định đáp án chính xác nhất ({type_label}).
TÀI LIỆU:
{context}

CÂU HỎI: {question}
PHƯƠNG ÁN:
{options_block}

ỨNG VIÊN:
{candidates_block}

Trả về DUY NHẤT JSON:
```json
{{"reasoning": "Đối chiếu trực tiếp tài liệu để chọn ứng viên đúng", "answers": ["<chữ cái đúng>"], "citations": ["Trang ..."]}}
```"""


ATOMIC_OPTION_VERIFY_PROMPT = """Bạn đang kiểm tra ĐỘC LẬP DUY NHẤT 1 phương án ({letter}) của một câu hỏi CHỌN NHIỀU ĐÁP ÁN. Trả lời hoàn toàn bằng TIẾNG VIỆT.
Quy tắc nghiêm ngặt:
- Đọc kỹ yêu cầu câu hỏi, đặc biệt phát hiện từ PHỦ ĐỊNH ("KHÔNG thuộc", "KHÔNG phải", "SAI", "ngoại trừ"):
  + Nếu câu hỏi là PHỦ ĐỊNH: chỉ đánh `"select": true` khi phương án ({letter}) THỎA MÃN yêu cầu phủ định (tức là KHÔNG thuộc nhóm nêu trong đề / SAI so với tài liệu). Nếu phương án ({letter}) CÓ thuộc / ĐÚNG thì đánh `"select": false`.
  + Nếu câu hỏi là KHẲNG ĐỊNH và phương án ({letter}) liệt kê nhiều mục/giao thức: kiểm tra TỪNG mục một trong TÀI LIỆU. CHỈ đánh `"select": true` khi TẤT CẢ các mục đều đáp ứng yêu cầu đề bài; nếu có dù chỉ 1 mục sai nhóm/mâu thuẫn tài liệu thì `"select": false`.
- Không được suy diễn ngoài TÀI LIỆU; nếu TÀI LIỆU xác nhận từng mục thuộc đúng nhóm hỏi (kể cả phân loại chung như bus trường / bus cảm biến-chấp hành / bus công nghiệp), hãy kết luận chính xác theo nguyên văn sách.

TÀI LIỆU ĐỐI CHỨNG RIÊNG CHO PHƯƠNG ÁN {letter}:
{context}

CÂU HỎI GỐC: {question}
PHƯƠNG ÁN CẦN KIỂM TRA ({letter}): {option_text}

Trả về DUY NHẤT JSON:
```json
{{"reasoning": "Kiểm tra ngắn từng mục trong phương án {letter} theo tài liệu (1-2 câu)", "select": true/false, "citations": ["Trang ..."]}}
```"""
