#!/usr/bin/env python3
"""
End-to-end GPU Benchmark on Colab Pro (T4 / L4 / A100):
Evaluates our Offline Hybrid RAG (Dual-BM25 + BGE-M3 + BGE-Reranker-v2-M3 + Parent-Child)
with local vLLM server across:
  1. 10 official sample questions (single, multi, true/false, calculation)
  2. Additional cross-chapter technical questions covering all 5 chapters
  3. Ablation comparison: Single-pass (1/1) vs Self-Consistency Voting (3/3 + Judge)
"""

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app import _load_sample_docx
from src.config import Settings
from src.retriever import HybridRetriever
from src.solver import OfflineRAGSolver, parse_raw_question

SAMPLE_GOLD = {
    1: ["A"],
    2: ["A", "B", "C"],
    3: ["A"],
    4: ["A"],
    5: ["A"],
    6: ["A", "B", "C"],
    7: ["A"],
    8: ["A"],
    9: ["A"],
    10: ["B"],
}

# Independent cross-chapter questions (grounded strictly in Hoang Minh Son, 2006 textbook)
EXTRA_BENCHMARK = [
    {
        "id": 11,
        "raw_text": (
            "Câu 11. (Chọn 1 đáp án) Chuẩn mạng nào sau đây sử dụng cấu trúc mạng hình sao và cáp xoắn cặp?\n"
            "A. 10BASE-T\nB. 10BASE2\nC. 10BASE5\nD. Token Ring"
        ),
        "gold": ["A"],
    },
    {
        "id": 12,
        "raw_text": (
            "Câu 12. (Chọn 1 đáp án) Trong mạng CAN (Controller Area Network), chiều dài ô dữ liệu (Data Field) "
            "của một khung dữ liệu nằm trong khoảng bao nhiêu byte?\n"
            "A. 0 đến 8 byte\nB. 1 đến 64 byte\nC. 8 đến 255 byte\nD. Cố định 16 byte"
        ),
        "gold": ["A"],
    },
    {
        "id": 13,
        "raw_text": (
            "Câu 13. (Chọn 1 đáp án) Trong chuẩn truyền dẫn RS-485, chế độ truyền dẫn được sử dụng phổ biến đối với cấu trúc bus là gì?\n"
            "A. Hai chiều gián đoạn (bán song công - half-duplex) trên một đôi dây xoắn\n"
            "B. Truyền song song 8 bit đồng thời\n"
            "C. Truyền tương tự 4-20 mA một chiều\n"
            "D. Truyền dải rộng phân chia tần số (FDM)"
        ),
        "gold": ["A"],
    },
    {
        "id": 14,
        "raw_text": (
            "Câu 14. (Chọn 1 đáp án) Đối với cáp đôi dây xoắn không có vỏ bọc chắn nhiễu (UTP) trong mạng truyền thông công nghiệp, "
            "tốc độ truyền thường bị hạn chế ở mức nào và chiều dài tối đa không dùng bộ lặp là bao nhiêu?\n"
            "A. 167 kbit/s và 200 m\nB. 12 Mbit/s và 3000 m\nC. 100 Mbit/s và 1000 m\nD. 10 Mbit/s và 500 m"
        ),
        "gold": ["A"],
    },
    {
        "id": 15,
        "raw_text": (
            "Câu 15. (Chọn 1 đáp án) Trong mạng CAN, đa thức phát CRC chuẩn 15 bit có bậc cao nhất là bao nhiêu?\n"
            "A. X^15\nB. X^8\nC. X^16\nD. X^32"
        ),
        "gold": ["A"],
    },
    {
        "id": 16,
        "raw_text": (
            "Câu 16. (Chọn 1 đáp án) Trong chuẩn AS-i (Actuator Sensor Interface), phương pháp mã hóa bit nào được sử dụng?\n"
            "A. Điều chế xung xoay chiều APM (Alternating Pulse Modulation)\n"
            "B. Mã hóa NRZ không nhồi bit\n"
            "C. Điều chế pha QPSK\n"
            "D. Mã hóa 4B/5B"
        ),
        "gold": ["A"],
    },
    {
        "id": 17,
        "raw_text": (
            "Câu 17. (Chọn nhiều đáp án) Những thành phần nào sau đây thuộc 3 phiên bản/giao thức chính của họ PROFIBUS?\n"
            "A. PROFIBUS-DP\nB. PROFIBUS-PA\nC. PROFIBUS-FMS\nD. PROFIBUS-CAN"
        ),
        "gold": ["A", "B", "C"],
    },
    {
        "id": 18,
        "raw_text": (
            "Câu 18. (Đúng/sai) Trong mạng CAN, bit trội (dominant bit) tương ứng với mức logic 0 và bit lặn (recessive bit) tương ứng với mức logic 1.\n"
            "A. Đúng     B. Sai"
        ),
        "gold": ["A"],
    },
    {
        "id": 19,
        "raw_text": (
            "Câu 19. (Chọn 1 đáp án) Một tuyến cáp có tốc độ truyền bit v = 1 Mbit/s (mỗi nhịp truyền 1 bit). Chu kỳ của một bit (TB) bằng bao nhiêu?\n"
            "A. 1 μs\nB. 10 μs\nC. 0,1 μs\nD. 1 ms"
        ),
        "gold": ["A"],
    },
    {
        "id": 20,
        "raw_text": (
            "Câu 20. (Đúng/sai) Kỹ thuật truyền tải dải rộng (broadband) và dồn kênh phân tần đóng vai trò chủ đạo trong hầu hết các hệ thống bus trường công nghiệp.\n"
            "A. Đúng     B. Sai"
        ),
        "gold": ["B"],
    },
]


async def evaluate_mode(solver: OfflineRAGSolver, items: list[dict], use_voting: bool, label: str) -> dict:
    correct = 0
    latencies = []
    details = []
    print(f"\n===== MODE: {label} (voting={use_voting}) =====", flush=True)
    for item in items:
        qid = item["id"]
        pq = parse_raw_question(item["raw_text"])
        res = await solver.solve(
            question=pq.question,
            options=pq.options,
            question_type=pq.question_type,
            use_voting=use_voting,
        )
        gold = sorted(item["gold"])
        ok = sorted(res.answers) == gold
        correct += int(ok)
        latencies.append(res.latency_ms)
        print(
            f"  [{'PASS' if ok else 'FAIL'}] Q{qid:02d} ({res.question_type:10s} calc={str(res.used_calculator):5s} "
            f"cons={res.consensus:20s}) pred={res.answers} gold={gold} {res.latency_ms/1000:.2f}s",
            flush=True,
        )
        details.append(
            {
                "id": qid,
                "type": res.question_type,
                "used_calculator": res.used_calculator,
                "consensus": res.consensus,
                "pred": res.answers,
                "gold": gold,
                "pass": ok,
                "latency_ms": res.latency_ms,
            }
        )
    avg_s = (sum(latencies) / len(latencies)) / 1000.0 if latencies else 0.0
    p95_s = sorted(latencies)[int(0.95 * (len(latencies) - 1))] / 1000.0 if latencies else 0.0
    acc = 100.0 * correct / max(1, len(items))
    print(
        f"==> {label}: {correct}/{len(items)} ({acc:.1f}%) | avg={avg_s:.2f}s | p95={p95_s:.2f}s",
        flush=True,
    )
    return {
        "label": label,
        "correct": correct,
        "total": len(items),
        "accuracy_pct": round(acc, 2),
        "avg_latency_s": round(avg_s, 2),
        "p95_latency_s": round(p95_s, 2),
        "details": details,
    }


async def main():
    cfg = Settings()
    ret = HybridRetriever(cfg)
    ret.load()
    solver = OfflineRAGSolver(ret, cfg)

    health = await solver.check_llm_health()
    print("LLM Health:", health, flush=True)
    if not health.get("connected"):
        raise RuntimeError(f"vLLM not reachable at {cfg.vllm_base_url}")

    samples = _load_sample_docx(cfg.sample_questions_path)
    all_items = [{"id": s["id"], "raw_text": s["raw_text"], "gold": SAMPLE_GOLD[s["id"]]} for s in samples]
    all_items.extend(EXTRA_BENCHMARK)

    r_single = await evaluate_mode(solver, all_items, use_voting=False, label=f"{cfg.llm_model} | Single-Pass")
    r_voting = await evaluate_mode(solver, all_items, use_voting=True, label=f"{cfg.llm_model} | Voting 3x + Judge")

    out_path = Path(os.getenv("BENCHMARK_OUT", "/content/benchmark_report.json"))
    out_path.write_text(
        json.dumps({"model": cfg.llm_model, "single_pass": r_single, "voting": r_voting}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved benchmark report -> {out_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
