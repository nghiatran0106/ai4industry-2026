#!/usr/bin/env python3
"""
Scientific Multi-Model & Ablation Evaluation Harness on Colab Pro GPU.
Benchmarks multiple open-weight <= 7B models on the exact same 60-question benchmark
(10 Public Samples + 50 Independent Golden Questions spanning all 5 chapters & 5 categories):
  - Overall accuracy, Public 10q accuracy, Golden 50q accuracy
  - Per-category accuracy: single_lookup, calculation, multi_select, true_false, table_protocol
  - Average & P95 latency (seconds/question)
  - Ablation: Single-pass vs Parallel Self-Consistency Voting (3x + Judge)

Usage (on Colab T4 / L4 / A100):
    python scripts/colab_multi_model_eval.py --models "Qwen/Qwen2.5-7B-Instruct-AWQ,Qwen/Qwen3-4B,Qwen/Qwen2.5-3B-Instruct"
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.app import _load_sample_docx
from src.config import Settings
from src.retriever import HybridRetriever
from src.solver import OfflineRAGSolver, parse_raw_question

SAMPLE_GOLD = {
    1: ("single_lookup", ["A"]),
    2: ("multi_select", ["A", "B", "C"]),
    3: ("single_lookup", ["A"]),
    4: ("calculation", ["A"]),
    5: ("single_lookup", ["A"]),
    6: ("multi_select", ["A", "B", "C"]),
    7: ("single_lookup", ["A"]),
    8: ("single_lookup", ["A"]),
    9: ("true_false", ["A"]),
    10: ("true_false", ["B"]),
}


def start_vllm_server(model_name: str, port: int = 8001) -> subprocess.Popen:
    import torch

    major, _ = torch.cuda.get_device_capability() if torch.cuda.is_available() else (8, 0)
    dtype = "bfloat16" if major >= 8 else "half"
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_name,
        "--dtype",
        dtype,
        "--max-model-len",
        "6144",
        "--gpu-memory-utilization",
        "0.78",
        "--enable-prefix-caching",
        "--port",
        str(port),
        "--api-key",
        "offline-local-key",
        "--served-model-name",
        model_name,
    ]
    if major < 8:
        cmd.append("--enforce-eager")
    if "awq" in model_name.lower():
        cmd.extend(["--quantization", "awq" if major < 8 else "awq_marlin"])

    log_file = open(f"/tmp/vllm_{model_name.replace('/', '_')}.log", "w")
    print(f"\n>>> Starting vLLM for {model_name} (dtype={dtype}, port={port})...", flush=True)
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)

    # Wait until ready (up to 420s for first download)
    url = f"http://127.0.0.1:{port}/v1/models"
    t0 = time.time()
    while time.time() - t0 < 420:
        if proc.poll() is not None:
            log_file.close()
            tail = Path(log_file.name).read_text()[-1500:]
            raise RuntimeError(f"vLLM exited early for {model_name}:\n{tail}")
        try:
            r = httpx.get(url, headers={"Authorization": "Bearer offline-local-key"}, timeout=2.0)
            if r.status_code == 200:
                print(f">>> vLLM READY for {model_name} in {time.time() - t0:.1f}s!", flush=True)
                return proc
        except Exception:
            pass
        time.sleep(3)
    proc.terminate()
    raise TimeoutError(f"vLLM failed to start within 420s for {model_name}")


def stop_vllm_server(proc: subprocess.Popen):
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    time.sleep(3)


async def eval_dataset(
    solver: OfflineRAGSolver,
    items: list[dict],
    use_voting: bool,
    tag: str,
    concurrency: int = 6,
) -> dict:
    correct = 0
    pub_ok, pub_tot = 0, 0
    std_ok, std_tot = 0, 0
    hard_ok, hard_tot = 0, 0
    gold_ok, gold_tot = 0, 0
    cat_stats = defaultdict(lambda: [0, 0])
    latencies = []
    details = []
    json_ok = 0

    print(f"\n--- Running {tag} ({len(items)} questions, voting={use_voting}, conc={concurrency}) ---", flush=True)
    sem = asyncio.Semaphore(max(1, concurrency))
    t_wall0 = time.perf_counter()

    async def _run_one(item: dict):
        async with sem:
            pq = parse_raw_question(item["raw_text"])
            res = await solver.solve(
                question=pq.question,
                options=pq.options,
                question_type=pq.question_type,
                use_voting=use_voting,
            )
            return item, res

    results_list = await asyncio.gather(*[_run_one(it) for it in items])
    wall_s = time.perf_counter() - t_wall0

    for idx, (item, res) in enumerate(results_list, start=1):
        gold = sorted(item["gold"])
        ok = sorted(res.answers) == gold
        correct += int(ok)
        if res.answers:
            json_ok += 1
        cat = item["category"]
        cat_stats[cat][0] += int(ok)
        cat_stats[cat][1] += 1
        if item["split"] == "public":
            pub_ok += int(ok)
            pub_tot += 1
        else:
            gold_ok += int(ok)
            gold_tot += 1
            if item["split"] == "golden_hard":
                hard_ok += int(ok)
                hard_tot += 1
            else:
                std_ok += int(ok)
                std_tot += 1
        latencies.append(res.latency_ms)

        if not ok:
            print(
                f"  [FAIL] {item['id']:4s} ({cat:14s} | {res.consensus:18s}) "
                f"pred={res.answers} gold={gold} | reason={res.reasoning[:120]}",
                flush=True,
            )
        details.append(
            {
                "id": item["id"],
                "split": item["split"],
                "category": cat,
                "question_type": res.question_type,
                "used_calculator": res.used_calculator,
                "consensus": res.consensus,
                "pred": res.answers,
                "gold": gold,
                "pass": ok,
                "reasoning": res.reasoning[:260],
                "calc_output": res.calc_output[:200],
                "latency_ms": res.latency_ms,
            }
        )

    avg_s = (sum(latencies) / len(latencies)) / 1000.0 if latencies else 0.0
    p95_s = sorted(latencies)[int(0.95 * (len(latencies) - 1))] / 1000.0 if latencies else 0.0
    summary = {
        "tag": tag,
        "use_voting": use_voting,
        "overall_correct": correct,
        "overall_total": len(items),
        "overall_acc": round(100.0 * correct / max(1, len(items)), 2),
        "public_acc": round(100.0 * pub_ok / max(1, pub_tot), 2),
        "public_score": f"{pub_ok}/{pub_tot}",
        "golden_acc": round(100.0 * gold_ok / max(1, gold_tot), 2),
        "golden_score": f"{gold_ok}/{gold_tot}",
        "std_acc": round(100.0 * std_ok / max(1, std_tot), 2) if std_tot else None,
        "std_score": f"{std_ok}/{std_tot}" if std_tot else None,
        "hard_acc": round(100.0 * hard_ok / max(1, hard_tot), 2) if hard_tot else None,
        "hard_score": f"{hard_ok}/{hard_tot}" if hard_tot else None,
        "json_valid_pct": round(100.0 * json_ok / max(1, len(items)), 2),
        "avg_latency_s": round(avg_s, 2),
        "p95_latency_s": round(p95_s, 2),
        "wall_time_s": round(wall_s, 1),
        "by_category": {
            k: {"correct": v[0], "total": v[1], "acc": round(100.0 * v[0] / max(1, v[1]), 1)}
            for k, v in sorted(cat_stats.items())
        },
        "details": details,
    }
    print(
        f"==> {tag}: OVERALL={summary['overall_acc']}% ({correct}/{len(items)}) | "
        f"PUB={summary['public_score']} STD={summary['std_score']} HARD={summary['hard_score']} | "
        f"wall={wall_s:.1f}s avg={avg_s:.2f}s",
        flush=True,
    )
    return summary


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        default="Qwen/Qwen2.5-7B-Instruct-AWQ,Qwen/Qwen3-4B,Qwen/Qwen2.5-3B-Instruct",
        help="Comma-separated list of <=7B models to evaluate",
    )
    parser.add_argument("--golden", default=str(ROOT / "data" / "eval" / "golden_dataset.json"))
    parser.add_argument("--out", default=str(ROOT / "data" / "eval" / "multi_model_eval_results.json"))
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--voting-for-top", action="store_true", help="Run 3x voting ablation on best model(s)")
    args = parser.parse_args()

    # Load Retriever ONCE on GPU (or CPU if tight on T4 VRAM alongside vLLM)
    os.environ["DEVICE"] = os.getenv("RETRIEVER_DEVICE", "cpu")
    base_cfg = Settings()
    ret = HybridRetriever(base_cfg)
    ret.load()

    # Load 10 Public Samples + 50 Golden Questions = 60 questions
    samples = _load_sample_docx(base_cfg.sample_questions_path)
    items: list[dict] = []
    for s in samples:
        cat, gold = SAMPLE_GOLD[s["id"]]
        items.append({"id": f"P{s['id']:02d}", "split": "public", "category": cat, "raw_text": s["raw_text"], "gold": gold})
    golden = json.loads(Path(args.golden).read_text(encoding="utf-8"))
    for g in golden:
        items.append(
            {
                "id": g["id"],
                "split": "golden",
                "category": g["category"],
                "raw_text": g["raw_text"],
                "gold": g["gold"],
            }
        )
    print(f"Loaded total {len(items)} benchmark questions (10 public + {len(golden)} golden).", flush=True)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    results = []

    for model_name in models:
        proc = None
        try:
            proc = start_vllm_server(model_name, port=args.port)
            cfg = Settings(
                vllm_base_url=f"http://127.0.0.1:{args.port}/v1",
                llm_model=model_name,
                llm_timeout_sec=90.0,
            )
            solver = OfflineRAGSolver(ret, cfg)

            res_1x = await eval_dataset(solver, items, use_voting=False, tag=f"{model_name} (1-pass)")
            results.append(res_1x)

            # Run 3x Voting + Judge ablation for strong contenders (>= 70% single-pass)
            if args.voting_for_top and res_1x["overall_acc"] >= 70.0:
                res_3x = await eval_dataset(solver, items, use_voting=True, tag=f"{model_name} (3x Voting + Judge)")
                results.append(res_3x)
        except Exception as e:
            print(f"ERROR evaluating {model_name}: {e}", flush=True)
            results.append({"tag": model_name, "error": str(e)})
        finally:
            if proc is not None:
                stop_vllm_server(proc)
            # Save incremental checkpoint after every model
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ FINAL MULTI-MODEL LEADERBOARD ================")
    ranked = sorted([r for r in results if "overall_acc" in r], key=lambda x: (-x["overall_acc"], x["avg_latency_s"]))
    for rank, r in enumerate(ranked, start=1):
        print(
            f"#{rank} {r['tag']:45s} | Overall={r['overall_acc']:5.1f}% | "
            f"Public={r['public_score']} | Golden={r['golden_score']} | avg={r['avg_latency_s']:.2f}s"
        )


if __name__ == "__main__":
    asyncio.run(main())
