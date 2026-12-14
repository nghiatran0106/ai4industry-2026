"""Automated unit & integration tests for AI4Industry 2026 Offline RAG pipeline (v2)."""

import asyncio
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Force fast CPU BM25 mode in local CI tests (no GPU / vLLM required)
os.environ["ENABLE_DENSE"] = "0"
os.environ["ENABLE_RERANKER"] = "0"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app import _load_sample_docx, app
from src.calculator import run_safe_calculation
from src.config import Settings
from src.retriever import HybridRetriever
from src.solver import OfflineRAGSolver, _format_context, parse_raw_question


def test_safe_calculator_q4_physics():
    code = """
import math
eps = 2.3
l = 600.0
c = 3e8
v_s = c / math.sqrt(eps)
T_S = l / v_s
v_bit = 500e3
T_B = 1.0 / v_bit
ratio = T_S / T_B
print(f"T_S={T_S*1e6:.2f}us, T_B={T_B*1e6:.2f}us, ratio={ratio:.2f}")
"""
    res = run_safe_calculation(code)
    assert res.ok, res.error
    assert abs(res.variables["ratio"] - 1.516575) < 0.05
    assert abs(res.variables["T_B"] - 2e-6) < 1e-9


def test_safe_calculator_blocks_unsafe_imports():
    res = run_safe_calculation("import os\nprint(os.listdir('.'))")
    assert not res.ok
    assert "Only 'math' import is allowed" in res.error


def test_parse_all_10_sample_questions():
    cfg = Settings()
    samples = _load_sample_docx(cfg.sample_questions_path)
    assert len(samples) == 10

    parsed = [parse_raw_question(s["raw_text"]) for s in samples]
    assert parsed[0].question_type == "single"
    assert parsed[1].question_type == "multi"
    assert parsed[2].question_type == "single"
    assert parsed[3].question_type == "single"
    assert parsed[3].needs_calculation is True
    assert parsed[4].question_type == "single"
    assert parsed[5].question_type == "multi"
    assert parsed[6].question_type == "single"
    assert parsed[7].question_type == "single"
    assert parsed[8].question_type == "true_false"
    assert parsed[9].question_type == "true_false"

    for i, pq in enumerate(parsed):
        if pq.question_type == "true_false":
            assert set(pq.options.keys()) == {"A", "B"}, f"Q{i+1}: {pq.options}"
        else:
            assert set(pq.options.keys()) == {"A", "B", "C", "D"}, f"Q{i+1}: {pq.options}"


def test_parent_child_retrieval_recall_on_sample_questions():
    cfg = Settings()
    ret = HybridRetriever(cfg)
    ret.load()
    assert len(ret.chunks) > 500
    assert len(ret.parents) > 200

    samples = _load_sample_docx(cfg.sample_questions_path)
    expected_keywords = {
        1: ["bus trường", "xí nghiệp"],
        2: ["profibus", "as-i"],
        3: ["chu kỳ bit", "tốc độ bit"],
        4: ["polyethylen", "lan truyền"],
        5: ["osi", "7"],
        6: ["tcp/ip", "ftp"],
        7: ["hamming", "parity"],
        8: ["xoắn", "bus trường"],
        9: ["nối tiếp", "công nghiệp"],
        10: ["tiếng nói", "hình ảnh"],
    }
    for s in samples:
        pq = parse_raw_question(s["raw_text"])
        hits = ret.retrieve_for_mcq(pq.question, pq.options, pq.question_type, top_k=5)
        assert hits and hits[0].parent_text, f"Q{s['id']} missing parent_text"
        ctx = _format_context(hits, expand_parents=True, parent_expand_top_n=3)
        assert "Toàn trang gốc" in ctx
        joined = " ".join(h.chunk.search_text.lower() for h in hits)
        assert any(kw in joined for kw in expected_keywords[s["id"]]), f"Q{s['id']} missed retrieval keywords"


def test_voting_and_judge_resolution():
    cfg = Settings(enable_guided_json=False)
    ret = HybridRetriever(cfg)
    ret.load()
    solver = OfflineRAGSolver(ret, cfg)

    # Simulate 3 parallel calls disagreeing (A, B, A) -> Judge picks A
    replies = iter([
        '```json\n{"answers": ["A"], "reasoning": "Path 1", "citations": ["Trang 5"]}\n```',
        '```json\n{"answers": ["B"], "reasoning": "Path 2", "citations": ["Trang 5"]}\n```',
        '```json\n{"answers": ["A"], "reasoning": "Path 3", "citations": ["Trang 5"]}\n```',
        '```json\n{"answers": ["A"], "reasoning": "Judge verified A", "citations": ["Trang 5"]}\n```',
    ])

    async def fake_chat(prompt, max_tokens=None, temperature=None):
        return next(replies)

    solver._chat_completion = fake_chat  # type: ignore[method-assign]
    res = asyncio.run(
        solver.solve(
            question="Trong mô hình phân cấp chức năng, thứ tự từ dưới lên trên là gì?",
            options={"A": "Bus trường -> Bus hệ thống", "B": "Ngược lại", "C": "X", "D": "Y"},
            question_type="single",
            force_calculator=False,
            use_voting=True,
        )
    )
    assert res.answers == ["A"]
    assert "Judge" in res.consensus


def test_instant_textbook_formula_precalculator():
    from src.formula_solver import precompute_textbook_formulas

    code, out = precompute_textbook_formulas(
        "Một tuyến cáp Polyethylen (ε = 2,3) có chiều dài l = 600 m, tốc độ truyền bit v = 500 kbit/s. Tính tỷ số TS/TB?"
    )
    assert "1.5" in out and "3" in out and "2" in out

    _, out_csma = precompute_textbook_formulas("Theo điều kiện CSMA/CA với v = 500 kbit/s thì chiều dài tối đa bằng bao nhiêu?")
    assert "200 m" in out_csma

    _, out_awg = precompute_textbook_formulas("Cáp STP cỡ 24 AWG dài 500 m có điện trở bằng bao nhiêu?")
    assert "89" in out_awg


def test_calculator_self_correction():
    cfg = Settings(enable_guided_json=False)
    ret = HybridRetriever(cfg)
    ret.load()
    solver = OfflineRAGSolver(ret, cfg)

    replies = iter([
        # First code attempt has deliberate runtime error
        "```python\nval = 1 / 0\nprint(val)\n```",
        # Auto-fix attempt succeeds
        "```python\nans = 12 * 8 + 4\nprint(ans)\n```",
        # Final answer (1-pass)
        '```json\n{"answers": ["A"], "reasoning": "100", "citations": ["Trang 1"]}\n```',
    ])

    async def fake_chat(prompt, max_tokens=None, temperature=None):
        return next(replies)

    solver._chat_completion = fake_chat  # type: ignore[method-assign]
    res = asyncio.run(
        solver.solve(
            question="Một khung tùy biến có 12 ô, mỗi ô 8 đơn vị và 4 đơn vị phụ. Tổng bằng bao nhiêu?",
            options={"A": "100", "B": "90", "C": "80", "D": "70"},
            question_type="single",
            force_calculator=True,
            use_voting=False,
        )
    )
    assert res.answers == ["A"]
    assert "100" in res.calc_output


def test_fastapi_endpoints():
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        data = r.json()
        assert data["chunks_loaded"] > 500
        assert data["parents_loaded"] > 200
        assert data["offline_mode"] is True

        r2 = client.get("/")
        assert r2.status_code == 200
        assert "AI4Industry 2026" in r2.text

        r3 = client.post("/api/search", json={"query": "10BASE-T hình sao cáp xoắn cặp", "top_k": 5})
        assert r3.status_code == 200
        assert len(r3.json()["results"]) == 5

        r4 = client.post(
            "/api/parse",
            json={"raw_text": "Câu 9. (Đúng/sai) Mạng truyền thông công nghiệp dùng truyền nối tiếp.\nA. Đúng   B. Sai"},
        )
        assert r4.status_code == 200
        assert r4.json()["question_type"] == "true_false"
        assert r4.json()["options"] == {"A": "Đúng", "B": "Sai"}


def test_offline_image_ocr_light_and_dark_slides():
    import base64
    import io
    from PIL import Image, ImageDraw, ImageFont
    from src.ocr_image import ocr_question_image_bytes

    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 26)
    lines = [
        "Câu 5. (Chọn 1 đáp án) Trong mô hình OSI có bao nhiêu lớp?",
        "A. 7 lớp",
        "B. 4 lớp",
        "C. 5 lớp",
        "D. 3 lớp",
    ]

    for dark_mode in (False, True):
        bg = (15, 37, 87) if dark_mode else (255, 255, 255)
        fg = (255, 255, 255) if dark_mode else (15, 23, 42)
        img = Image.new("RGB", (980, 320), color=bg)
        draw = ImageDraw.Draw(img)
        for i, ln in enumerate(lines):
            draw.text((30, 30 + i * 50), ln, fill=fg, font=font)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        res = ocr_question_image_bytes(buf.getvalue())
        assert res.inverted is dark_mode
        assert "OSI" in res.raw_text
        assert set(res.parsed.options.keys()) >= {"A", "B", "C", "D"}

        # Also test FastAPI base64 endpoint on dark-mode slide
        if dark_mode:
            b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
            with TestClient(app) as client:
                r = client.post("/api/ocr-question-b64", json={"image_base64": b64})
                assert r.status_code == 200
                assert r.json()["inverted"] is True
                assert "A" in r.json()["options"]


def test_all_offline_tools():
    from src.tools import OfflineToolRegistry

    cfg = Settings()
    ret = HybridRetriever(cfg)
    ret.load()
    reg = OfflineToolRegistry(ret)

    obs1, sum1, ok1 = reg.execute("search_textbook", {"query": "10BASE-T hình sao", "top_k": 3})
    assert ok1 and "Trang sách" in obs1

    obs2, sum2, ok2 = reg.execute("read_full_page", {"page": "105"})
    assert ok2 and "AWG" in obs2

    obs3, sum3, ok3 = reg.execute("lookup_table_or_formula", {"topic": "Bảng 3.1 AWG STP"})
    assert ok3 and "0.106" in obs3

    obs4, sum4, ok4 = reg.execute(
        "verify_option",
        {"option_letter": "A", "option_text": "PROFIBUS, CAN", "question_context": "bus trường"},
    )
    assert ok4 and "PROFIBUS" in obs4

    obs5, sum5, ok5 = reg.execute("python_calculator", {"code": "import math\nprint(round(1/math.sqrt(2.3), 3))"})
    assert ok5 and "0.659" in obs5


def test_agent_tool_calling_loop_and_calc_guardrail():
    from src.agent import TechnicalRAGAgent

    cfg = Settings()
    ret = HybridRetriever(cfg)
    ret.load()
    ag = TechnicalRAGAgent(ret, cfg)

    # Simulate realistic multi-step Agent:
    # Step 1: tries to submit without calc -> Guardrail bounces it back!
    # Step 2: calls lookup_table_or_formula + python_calculator in parallel!
    # Step 3: calls submit_final_answer -> accepted!
    mock_msgs = iter([
        {
            "content": "",
            "tool_calls": [
                {"id": "c1", "function": {"name": "submit_final_answer", "arguments": '{"answers": ["A"], "reasoning": "guess"}'}}
            ],
        },
        {
            "content": "",
            "tool_calls": [
                {"id": "c2", "function": {"name": "lookup_table_or_formula", "arguments": '{"topic": "Polyethylen TS TB"}'}},
                {
                    "id": "c3",
                    "function": {
                        "name": "python_calculator",
                        "arguments": '{"code": "import math\\nratio = (600/(3e8/math.sqrt(2.3)))/(1/500e3)\\nprint(round(ratio, 2))"}',
                    },
                },
            ],
        },
        {
            "content": "",
            "tool_calls": [
                {
                    "id": "c4",
                    "function": {
                        "name": "submit_final_answer",
                        "arguments": '{"answers": ["A"], "reasoning": "Python calc = 1.52 ~ 1.5", "citations": ["Trang sách 19"]}',
                    },
                }
            ],
        },
    ])

    async def fake_llm_step(messages, use_native_tools=True, temperature=0.0):
        return next(mock_msgs)

    ag._llm_step = fake_llm_step  # type: ignore[method-assign]
    res, trace = asyncio.run(
        ag.solve(
            question="Một tuyến cáp Polyethylen (ε = 2,3) dài l = 600 m, v = 500 kbit/s. Tỷ số TS/TB bằng bao nhiêu?",
            options={"A": "1,5", "B": "0,5", "C": "3,0", "D": "0,15"},
            question_type="single",
            force_calculator=True,
        )
    )
    assert res.answers == ["A"]
    assert res.used_calculator is True
    assert "1.52" in res.calc_output
    tool_names = [t["tool"] for t in trace]
    assert "guardrail_check" in tool_names
    assert "lookup_table_or_formula" in tool_names
    assert "python_calculator" in tool_names
    assert "submit_final_answer" in tool_names


def test_smart_context_manager_cache_and_followup():
    from src.context_manager import SmartContextManager, pack_smart_context
    from src.formula_solver import precompute_textbook_formulas

    cfg = Settings()
    ret = HybridRetriever(cfg)
    ret.load()

    cm = SmartContextManager()
    q1 = "Một tuyến cáp Polyethylen (ε = 2,3) có chiều dài l = 600 m, tốc độ truyền bit v = 500 kbit/s. Tính tỷ số TS/TB?"
    opts1 = {"A": "1,5", "B": "0,5", "C": "3,0", "D": "0,15"}
    hits1 = ret.retrieve_for_mcq(q1, opts1, "single", top_k=4)

    # First turn: fresh
    d1 = cm.analyze("sess-1", q1, opts1, "single")
    assert d1.cache_hit is False
    assert d1.is_followup is False

    cm.record_turn(
        "sess-1",
        q1,
        opts1,
        "single",
        {"answers": ["A"], "answer_text": "A. 1,5", "reasoning": "TS/TB = 1.52", "calc_output": "TS/TB = 1.5166"},
        hits1,
    )

    # Exact repeat -> instant cache hit
    d_exact = cm.analyze("sess-1", q1, opts1, "single")
    assert d_exact.cache_hit is True
    assert d_exact.cached_response is not None
    assert d_exact.cached_response["answers"] == ["A"]

    # Follow-up reusing previous cable parameters (ε = 2,3; v = 500 kbit/s) with new l = 1200 m
    q2 = "Với cáp đó, nếu tăng chiều dài l = 1200 m thì tỷ số TS/TB bằng bao nhiêu?"
    opts2 = {"A": "3,0", "B": "1,5", "C": "6,0", "D": "0,75"}
    d_follow = cm.analyze("sess-1", q2, opts2, "single")
    assert d_follow.cache_hit is False
    assert d_follow.is_followup is True
    assert len(d_follow.reused_chunks) > 0
    assert "600 m" in d_follow.enriched_question

    # Instant formula pre-calculator inherits ε and v from enriched follow-up question while using new l = 1200 m!
    _, out2 = precompute_textbook_formulas(d_follow.enriched_question)
    assert "3.03" in out2 or "3.0" in out2

    ctx_text, merged = pack_smart_context(hits1[:2], d_follow.reused_chunks, d_follow.inherited_note)
    assert "NGỮ CẢNH KẾ THỪA" in ctx_text
    assert len(merged) >= 2

    cm.clear_session("sess-1")
    assert cm.get_session_summary("sess-1")["turns_in_window"] == 0


def test_pdf_citation_crop_and_endpoint():
    import time
    from src.pdf_citation import render_citation_crop

    cfg = Settings()
    pages_dir = cfg.data_dir / "page_images"

    t0 = time.perf_counter()
    crop_bytes = render_citation_crop(pages_dir, pdf_page=120, line_start=8, line_end=16, total_lines=30)
    dt_ms = (time.perf_counter() - t0) * 1000
    assert crop_bytes is not None and len(crop_bytes) > 5000
    assert crop_bytes[:2] == b"\xff\xd8"  # valid JPEG
    assert dt_ms < 500  # typically < 20ms

    full_bytes = render_citation_crop(pages_dir, pdf_page=120, line_start=8, line_end=16, total_lines=30, full_page=True)
    assert full_bytes is not None and len(full_bytes) > len(crop_bytes)

    with TestClient(app) as client:
        r = client.get("/api/page-crop/120?line_start=8&line_end=16&total_lines=30")
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("image/jpeg")
        assert r.content[:2] == b"\xff\xd8"

        r_full = client.get("/api/page-crop/120?line_start=8&line_end=16&total_lines=30&full=1")
        assert r_full.status_code == 200
        assert len(r_full.content) > 10000

        r_del = client.delete("/api/session/test-cleanup")
        assert r_del.status_code == 200
        assert r_del.json()["cleared"] is True


def test_stream_sse_think_citations_and_cache_hit():
    import json
    from src.app import solver as app_solver

    app_solver.context_mgr.exact_cache.clear()
    app_solver.context_mgr.clear_session("sse-test")

    async def fake_stream(prompt, max_tokens=None, temperature=None, enable_thinking=False):
        yield '{"answers": ["A"], "reasoning": "Tỷ số TS/TB tính được là 1.52 ≈ 1.5.", "citations": ["Trang sách 19"]}'

    orig_stream = app_solver._chat_completion_stream
    app_solver._chat_completion_stream = fake_stream  # type: ignore[method-assign]
    try:
        q_raw = (
            "Câu 4. Một tuyến cáp Polyethylen (ε = 2,3) có chiều dài l = 600 m, "
            "tốc độ truyền bit v = 500 kbit/s. Tỷ số TS/TB xấp xỉ bằng bao nhiêu?\n"
            "A. 1,5\nB. 0,5\nC. 3,0\nD. 0,15"
        )
        with TestClient(app) as client:
            r1 = client.post("/api/solve/stream", json={"raw_text": q_raw, "session_id": "sse-test"})
            assert r1.status_code == 200
            body1 = r1.text
            assert "event: think" in body1
            assert "event: retrieval" in body1
            assert "event: calc" in body1
            assert "event: done" in body1
            assert "/api/page-crop/" in body1
            assert "line_start" in body1

            # Second identical call must hit SmartContextManager cache instantaneously (no LLM call)
            r2 = client.post("/api/solve/stream", json={"raw_text": q_raw, "session_id": "sse-test"})
            assert r2.status_code == 200
            events = [blk for blk in r2.text.strip().split("\n\n") if blk.strip()]
            done_blocks = [b for b in events if b.startswith("event: done")]
            assert done_blocks
            done_json = json.loads(done_blocks[-1].split("data: ", 1)[1])
            assert done_json["answers"] == ["A"]
            assert "Cache" in done_json["consensus"]
    finally:
        app_solver._chat_completion_stream = orig_stream  # type: ignore[method-assign]


