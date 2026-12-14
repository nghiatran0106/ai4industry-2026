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
    cfg = Settings()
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


def test_calculator_self_correction():
    cfg = Settings()
    ret = HybridRetriever(cfg)
    ret.load()
    solver = OfflineRAGSolver(ret, cfg)

    replies = iter([
        # First code attempt has deliberate syntax/runtime error
        "```python\nval = 1 / 0\nprint(val)\n```",
        # Auto-fix attempt succeeds
        "```python\nimport math\nratio = (600 / (3e8 / math.sqrt(2.3))) / (1 / 500e3)\nprint(round(ratio, 2))\n```",
        # Final answer (1-pass)
        '```json\n{"answers": ["A"], "reasoning": "ratio=1.52 ~ 1.5", "citations": ["Trang 19"]}\n```',
    ])

    async def fake_chat(prompt, max_tokens=None, temperature=None):
        return next(replies)

    solver._chat_completion = fake_chat  # type: ignore[method-assign]
    res = asyncio.run(
        solver.solve(
            question="Một tuyến cáp Polyethylen (ε = 2,3) dài l = 600 m, v = 500 kbit/s. Tỷ số TS/TB bằng bao nhiêu?",
            options={"A": "1,5", "B": "0,5", "C": "3,0", "D": "0,15"},
            question_type="single",
            force_calculator=True,
            use_voting=False,
        )
    )
    assert res.answers == ["A"]
    assert "1.52" in res.calc_output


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
