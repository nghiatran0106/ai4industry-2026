#!/usr/bin/env python3
"""
Benchmark script: runs the full solver against sample_questions.docx (or any custom JSON eval set)
against a running local vLLM server, measuring accuracy and latency per question.

Usage:
    VLLM_BASE_URL=http://localhost:8000/v1 python scripts/03_benchmark_samples.py
"""

import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app import _load_sample_docx
from src.config import settings
from src.retriever import HybridRetriever
from src.solver import OfflineRAGSolver, parse_raw_question


# Reference ground truth for the 10 public sample questions (STRICTLY for offline evaluation only!)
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


async def main():
    ret = HybridRetriever(settings)
    ret.load()
    solver = OfflineRAGSolver(ret, settings)

    health = await solver.check_llm_health()
    print("LLM health:", health)
    if not health.get("connected"):
        print("ERROR: Start local vLLM server before running end-to-end benchmark.")
        sys.exit(1)

    samples = _load_sample_docx(settings.sample_questions_path)
    correct = 0
    latencies = []
    report = []

    for s in samples:
        qid = s["id"]
        pq = parse_raw_question(s["raw_text"])
        res = await solver.solve(
            question=pq.question,
            options=pq.options,
            question_type=pq.question_type,
        )
        gold = SAMPLE_GOLD.get(qid, [])
        is_ok = sorted(res.answers) == sorted(gold)
        correct += int(is_ok)
        latencies.append(res.latency_ms)
        status = "PASS" if is_ok else "FAIL"
        print(
            f"[{status}] Q{qid:02d} ({res.question_type:10s}, calc={str(res.used_calculator):5s}) "
            f"pred={res.answers} gold={gold} latency={res.latency_ms/1000:.2f}s"
        )
        report.append({"id": qid, "pass": is_ok, "pred": res.answers, "gold": gold, "latency_ms": res.latency_ms})

    avg_s = (sum(latencies) / len(latencies)) / 1000 if latencies else 0
    print(f"\n=== SUMMARY: {correct}/{len(samples)} ({100*correct/max(1,len(samples)):.1f}%) | avg_latency={avg_s:.2f}s ===")
    out = settings.data_dir / "processed" / "benchmark_results.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
