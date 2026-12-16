#!/usr/bin/env python3
"""
v6.0 Multi-Model & Multi-Method Scientific Evaluation Suite on Colab Pro L4 (Ada SM 89).
Evaluates 5 distinct configurations (both Qwen & Non-Qwen <= 7B + FP8 + N-gram Speculative Decoding)
on the exact same 90-question Golden benchmark (0% Data Leakage) + true concurrency=1 latency:
  1. Qwen/Qwen3-4B (v6 RAG: clean 860 chunks + Per-Entity Micro-Retrieval + Hybrid Think)
  2. Qwen/Qwen3-4B-Instruct-2507 (4.0B BF16, July-2025 refresh, pure fast non-thinking)
  3. Qwen/Qwen3-4B-Instruct-2507-FP8 (4.0B W8A8 FP8 hardware-accelerated on Ada L4/L40S)
     + A/B speed test with N-gram Prompt Lookup Speculative Decoding
  4. unsloth/gemma-3-4b-it (4.3B Non-Qwen — Google Gemma 3)
  5. microsoft/Phi-4-mini-instruct (3.8B Non-Qwen — Microsoft Phi-4)
"""

from __future__ import annotations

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


def load_all_90_items() -> list[dict]:
    items: list[dict] = []
    samples = _load_sample_docx(ROOT / "data" / "sample_questions.docx")
    for s in samples:
        sid = int(s["id"])
        cat, gold = SAMPLE_GOLD[sid]
        items.append({"id": f"P{sid:02d}", "split": "public", "category": cat, "raw_text": s["raw_text"], "gold": gold})
    for fname, split_name in (("golden_dataset.json", "golden_std"), ("golden_hard.json", "golden_hard")):
        p = ROOT / "data" / "eval" / fname
        if p.exists():
            for row in json.loads(p.read_text(encoding="utf-8")):
                items.append(
                    {
                        "id": row["id"],
                        "split": split_name,
                        "category": row["category"],
                        "raw_text": row["raw_text"],
                        "gold": row["gold"],
                    }
                )
    return items


def build_latency_subset(items: list[dict]) -> list[dict]:
    """15 representative questions (5 public + 5 std + 5 hard, including multi/calc/tf/table) for true conc=1 latency."""
    by_id = {it["id"]: it for it in items}
    pick_ids = [
        "P01", "P02", "P04", "P06", "P09",
        "G02", "G05", "G18", "G24", "G42",
        "H01", "H07", "H14", "H20", "H25",
    ]
    return [by_id[i] for i in pick_ids if i in by_id]


def start_vllm_server(
    model_name: str,
    port: int = 8001,
    extra_args: list[str] | None = None,
    gpu_mem: float = 0.72,
) -> subprocess.Popen:
    import torch

    major, minor = torch.cuda.get_device_capability() if torch.cuda.is_available() else (8, 0)
    sm = major * 10 + minor
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_name,
        "--max-model-len",
        "6144",
        "--gpu-memory-utilization",
        str(gpu_mem),
        "--enable-prefix-caching",
        "--enable-chunked-prefill",
        "--port",
        str(port),
        "--api-key",
        "offline-local-key",
        "--served-model-name",
        model_name,
    ]
    if "fp8" not in model_name.lower():
        cmd.extend(["--dtype", "bfloat16" if sm >= 80 else "half"])
    if "awq" in model_name.lower():
        cmd.extend(["--quantization", "awq_marlin" if sm >= 80 else "awq"])
    if sm >= 89:
        cmd.extend(["--kv-cache-dtype", "fp8"])
    if sm < 80:
        cmd.append("--enforce-eager")
    if "gemma-3" in model_name.lower():
        # Gemma-3-4B is multimodal by default; skip vision encoder to save VRAM & speed up text-only MCQ
        cmd.extend(["--limit-mm-per-prompt", "image=0"])
    if extra_args:
        cmd.extend(extra_args)

    safe_tag = model_name.replace("/", "_") + ("_spec" if extra_args else "")
    log_path = Path(f"/tmp/vllm_{safe_tag}.log")
    log_file = open(log_path, "w")
    env = os.environ.copy()
    if torch.cuda.device_count() >= 2:
        # Kaggle T4x2: isolate vLLM cleanly on GPU 0 (full 15 GB VRAM!), Retriever stays on GPU 1!
        env["CUDA_VISIBLE_DEVICES"] = "0"
    print(f"\n>>> Starting vLLM [{safe_tag}] SM={sm} gpus={torch.cuda.device_count()} cmd={' '.join(cmd[3:])}", flush=True)
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)

    url = f"http://127.0.0.1:{port}/v1/models"
    t0 = time.time()
    while time.time() - t0 < 480:
        if proc.poll() is not None:
            log_file.close()
            tail = log_path.read_text(errors="replace")[-1800:]
            raise RuntimeError(f"vLLM exited early for {safe_tag}:\n{tail}")
        try:
            r = httpx.get(url, headers={"Authorization": "Bearer offline-local-key"}, timeout=2.0)
            if r.status_code == 200:
                print(f">>> vLLM READY [{safe_tag}] in {time.time() - t0:.1f}s!", flush=True)
                return proc
        except Exception:
            pass
        time.sleep(3)
    proc.terminate()
    raise TimeoutError(f"vLLM timeout for {safe_tag}")


def stop_vllm_server(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    time.sleep(3)


async def run_eval(
    solver: OfflineRAGSolver,
    items: list[dict],
    tag: str,
    concurrency: int = 6,
) -> dict:
    sem = asyncio.Semaphore(max(1, concurrency))
    t_wall0 = time.perf_counter()

    async def _one(it: dict):
        async with sem:
            pq = parse_raw_question(it["raw_text"])
            res = await solver.solve(
                question=pq.question,
                options=pq.options,
                question_type=pq.question_type,
                use_voting=False,
            )
            return it, res

    outputs = await asyncio.gather(*[_one(it) for it in items])
    wall_s = time.perf_counter() - t_wall0

    correct = 0
    pub_ok = pub_tot = std_ok = std_tot = hard_ok = hard_tot = 0
    json_ok = 0
    cat_stats = defaultdict(lambda: [0, 0])
    lats: list[float] = []
    single_lats: list[float] = []
    multi_lats: list[float] = []
    details: list[dict] = []

    for it, res in outputs:
        gold = sorted(it["gold"])
        pred = sorted(res.answers)
        ok = pred == gold
        correct += int(ok)
        if pred:
            json_ok += 1
        cat = it["category"]
        cat_stats[cat][0] += int(ok)
        cat_stats[cat][1] += 1
        if it["split"] == "public":
            pub_ok += int(ok)
            pub_tot += 1
        elif it["split"] == "golden_std":
            std_ok += int(ok)
            std_tot += 1
        else:
            hard_ok += int(ok)
            hard_tot += 1
        lat_s = res.latency_ms / 1000.0
        lats.append(lat_s)
        if res.question_type == "multi":
            multi_lats.append(lat_s)
        else:
            single_lats.append(lat_s)
        details.append(
            {
                "id": it["id"],
                "split": it["split"],
                "category": cat,
                "question_type": res.question_type,
                "pred": pred,
                "gold": gold,
                "pass": ok,
                "consensus": res.consensus,
                "latency_ms": res.latency_ms,
                "reasoning": res.reasoning[:260],
            }
        )

    lats_sorted = sorted(lats)
    p50 = lats_sorted[len(lats_sorted) // 2] if lats_sorted else 0.0
    p95 = lats_sorted[min(len(lats_sorted) - 1, int(len(lats_sorted) * 0.95))] if lats_sorted else 0.0
    avg_s = sum(lats) / max(1, len(lats))
    avg_single = sum(single_lats) / max(1, len(single_lats))
    avg_multi = sum(multi_lats) / max(1, len(multi_lats))
    wrongs = [f"{d['id']}({d['category']}:{d['pred']}!={d['gold']})" for d in details if not d["pass"]]

    summary = {
        "tag": tag,
        "concurrency": concurrency,
        "overall_correct": correct,
        "overall_total": len(items),
        "overall_acc": round(100.0 * correct / max(1, len(items)), 2),
        "public_score": f"{pub_ok}/{pub_tot}",
        "std_score": f"{std_ok}/{std_tot}",
        "hard_score": f"{hard_ok}/{hard_tot}",
        "json_valid_pct": round(100.0 * json_ok / max(1, len(items)), 1),
        "avg_latency_s": round(avg_s, 2),
        "p50_latency_s": round(p50, 2),
        "p95_latency_s": round(p95, 2),
        "avg_single_s": round(avg_single, 2),
        "avg_multi_s": round(avg_multi, 2),
        "wall_time_s": round(wall_s, 1),
        "wrongs": wrongs,
        "by_category": {
            k: {"correct": v[0], "total": v[1], "acc": round(100.0 * v[0] / max(1, v[1]), 1)}
            for k, v in sorted(cat_stats.items())
        },
        "details": details,
    }
    print(
        f"=== {tag} ===\n"
        f"  Score: {correct}/{len(items)} ({summary['overall_acc']}%) | "
        f"Pub {summary['public_score']} | Std {summary['std_score']} | Hard {summary['hard_score']} | JSON {summary['json_valid_pct']}%\n"
        f"  Speed (conc={concurrency}): avg={avg_s:.2f}s (single={avg_single:.2f}s, multi={avg_multi:.2f}s) | p50={p50:.2f}s | p95={p95:.2f}s | wall={wall_s:.1f}s\n"
        f"  Wrongs ({len(wrongs)}): {', '.join(wrongs[:12])}",
        flush=True,
    )
    return summary


async def main() -> None:
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    sm = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
    print(f"GPU: {gpu_name} | Compute Capability: {sm}", flush=True)

    items = load_all_90_items()
    lat_subset = build_latency_subset(items)
    print(f"Loaded {len(items)} benchmark questions + {len(lat_subset)} conc=1 latency subset.", flush=True)

    # Load Hybrid Retriever ONCE (on GPU 1 if T4x2 so GPU 0 is 100% dedicated to vLLM!)
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    ret_device = "cuda:1" if n_gpus >= 2 else "auto"
    vllm_gpu_mem = 0.86 if n_gpus >= 2 else 0.72
    print(f"Detected {n_gpus} GPU(s) -> Retriever on {ret_device}, vLLM on GPU 0 (gpu_mem={vllm_gpu_mem})", flush=True)
    base_cfg = Settings(device=ret_device)
    retriever = HybridRetriever(base_cfg)
    retriever.load()

    out_path = ROOT / "data" / "eval" / "v6_phase2_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kaggle_out = Path("/kaggle/working/v6_phase2_results.json") if Path("/kaggle/working").exists() else None
    report: dict = {
        "gpu": f"{gpu_name} x{n_gpus}",
        "compute_capability": list(sm),
        "chunks_count": len(retriever.chunks),
        "experiments": [],
    }

    def _save():
        text = json.dumps(report, ensure_ascii=False, indent=2)
        out_path.write_text(text, encoding="utf-8")
        if kaggle_out is not None:
            kaggle_out.write_text(text, encoding="utf-8")

    # Phase 2 Matrix: Atomic Multi breakthrough + N-gram Speculative + FP8/AWQ + Non-Qwen (Gemma-3 & Phi-4)
    sm_num = sm[0] * 10 + sm[1]
    eval_conc = 6 if sm_num >= 80 else 4
    quant_exp = (
        {
            "name": "5_Qwen3-4B-Instruct-2507-FP8_AtomicMulti",
            "model": "Qwen/Qwen3-4B-Instruct-2507-FP8",
            "extra_args": [],
            "atomic_multi": True,
            "run_90q": True,
            "run_conc1": True,
        }
        if sm_num >= 89
        else {
            "name": "5_Qwen3-4B-AWQ_4bit_v6RAG",
            "model": "Qwen/Qwen3-4B-AWQ",
            "extra_args": [],
            "atomic_multi": False,
            "run_90q": True,
            "run_conc1": True,
        }
    )

    experiments = [
        {
            "name": "3_Qwen3-4B-Instruct-2507_AtomicMulti",
            "model": "Qwen/Qwen3-4B-Instruct-2507",
            "extra_args": [],
            "atomic_multi": True,
            "run_90q": True,
            "run_conc1": True,
        },
        {
            "name": "4_Qwen3-4B-Instruct-2507_NgramSpec_SpeedAB",
            "model": "Qwen/Qwen3-4B-Instruct-2507",
            "extra_args": [
                "--speculative-config",
                '{"method":"ngram","prompt_lookup_max":5,"num_speculative_tokens":4}',
            ],
            "atomic_multi": True,
            "run_90q": False,
            "run_conc1": True,
        },
        quant_exp,
        {
            "name": "6_Gemma-3-4B-IT_NonQwen_v6RAG",
            "model": "unsloth/gemma-3-4b-it",
            "extra_args": [],
            "atomic_multi": False,
            "run_90q": True,
            "run_conc1": True,
        },
        {
            "name": "7_Phi-4-Mini-Instruct_NonQwen_v6RAG",
            "model": "microsoft/Phi-4-mini-instruct",
            "extra_args": [],
            "atomic_multi": False,
            "run_90q": True,
            "run_conc1": True,
        },
    ]

    for exp in experiments:
        rec: dict = {"name": exp["name"], "model": exp["model"], "extra_args": exp["extra_args"], "atomic_multi": exp.get("atomic_multi", False), "status": "ok"}
        proc = None
        try:
            proc = start_vllm_server(exp["model"], port=8001, extra_args=exp["extra_args"], gpu_mem=vllm_gpu_mem)
            cfg = Settings(
                llm_model=exp["model"],
                vllm_base_url="http://127.0.0.1:8001/v1",
                vllm_api_key="offline-local-key",
                llm_timeout_sec=180.0,
                enable_atomic_multi=exp.get("atomic_multi", False),
            )
            solver = OfflineRAGSolver(retriever=retriever, cfg=cfg)
            # Warmup 1 call so CUDA graphs + XGrammar PDA are compiled before measuring latency
            pq0 = parse_raw_question(items[0]["raw_text"])
            await solver.solve(pq0.question, pq0.options, pq0.question_type, use_voting=False)

            if exp["run_90q"]:
                rec["eval_90q"] = await run_eval(solver, items, tag=f"{exp['name']} [90q]", concurrency=eval_conc)
            if exp["run_conc1"]:
                rec["latency_conc1_15q"] = await run_eval(
                    solver, lat_subset, tag=f"{exp['name']} [conc=1 15q]", concurrency=1
                )
        except Exception as e:
            print(f"!!! FAILED {exp['name']}: {e}", flush=True)
            rec["status"] = f"error: {e}"
        finally:
            stop_vllm_server(proc)
            report["experiments"].append(rec)
            _save()

    print("\n================ FINAL V6 BENCHMARK SUMMARY ================", flush=True)
    for rec in report["experiments"]:
        if rec["status"] != "ok":
            print(f"  {rec['name']:40s} | {rec['status']}", flush=True)
            continue
        e90 = rec.get("eval_90q")
        c1 = rec.get("latency_conc1_15q")
        s90 = f"{e90['overall_correct']}/{e90['overall_total']} ({e90['overall_acc']}%) Pub={e90['public_score']} Std={e90['std_score']} Hard={e90['hard_score']}" if e90 else "-"
        sc1 = f"conc1 avg={c1['avg_latency_s']}s (single={c1['avg_single_s']}s, multi={c1['avg_multi_s']}s, p95={c1['p95_latency_s']}s)" if c1 else "-"
        print(f"  {rec['name']:40s} | {s90} | {sc1}", flush=True)
    print(f"Saved complete report -> {out_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
