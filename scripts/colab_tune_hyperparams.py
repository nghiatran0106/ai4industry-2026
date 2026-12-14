#!/usr/bin/env python3
"""
Ultra-Fast Scientific Multi-Model & Hyperparameter Grid-Search Tuner on Colab Pro GPU (90-Question Suite):
  - 10 Public Sample Questions
  - 50 Standard Golden Questions (data/eval/golden_dataset.json)
  - 30 Hard / Adversarial Golden Questions (data/eval/golden_hard.json)

Optimization for Colab T4 (15 GB VRAM):
  - Stage 0 (~20s on GPU): Load full production HybridRetriever (BM25 + BGE-M3 + BGE-Reranker-v2-m3),
    pre-retrieve top-10 ranked parent-expanded hits for all 90 questions ONCE, then free GPU VRAM 100%
    so vLLM gets full VRAM with zero OOM and 0ms retrieval overhead across all 500+ evaluations!
  - Phase 1: Compare candidate <=7B models on all 90 questions (Qwen2.5-7B-Instruct-AWQ, Qwen3-4B, Qwen2.5-3B-Instruct).
  - Phase 2: Hyperparameter Grid Search on the 30 HARD/ADVERSARIAL questions for the winning model
    (temperature, top_p, repetition_penalty, final_top_k, voting, confidence_threshold).
  - Phase 3: Final Full 90-question verification with WINNING model + hyperparameters!
"""

import argparse
import asyncio
import gc
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.colab_multi_model_eval import SAMPLE_GOLD, eval_dataset, start_vllm_server, stop_vllm_server
from src.app import _load_sample_docx
from src.config import Settings
from src.retriever import HybridRetriever, RetrievedChunk
from src.solver import OfflineRAGSolver, parse_raw_question


class CachedRetriever:
    """Drop-in fast proxy for HybridRetriever serving exact GPU BGE-M3 + BGE-Reranker hits in <0.1ms."""

    def __init__(self, cache_map: dict[str, list[RetrievedChunk]]):
        self.cache_map = cache_map
        self.chunks = []
        self.parents = {}

    def retrieve_for_mcq(
        self,
        question: str,
        options: dict[str, str],
        question_type: str = "single",
        top_k: int = 7,
    ) -> list[RetrievedChunk]:
        hits = self.cache_map.get(question.strip(), [])
        return hits[:top_k]


def load_all_90_questions(cfg: Settings) -> list[dict]:
    items: list[dict] = []
    for s in _load_sample_docx(cfg.sample_questions_path):
        cat, gold = SAMPLE_GOLD[s["id"]]
        items.append({"id": f"P{s['id']:02d}", "split": "public", "category": cat, "raw_text": s["raw_text"], "gold": gold})

    for fname, split_name in [("golden_dataset.json", "golden_std"), ("golden_hard.json", "golden_hard")]:
        p = ROOT / "data" / "eval" / fname
        if p.exists():
            for g in json.loads(p.read_text(encoding="utf-8")):
                items.append(
                    {
                        "id": g["id"],
                        "split": split_name,
                        "category": g["category"],
                        "raw_text": g["raw_text"],
                        "gold": g["gold"],
                    }
                )
    return items


def precompute_gpu_retrieval(items: list[dict], cache_path: Path = Path("/tmp/pre_retrieved_90q.pkl")) -> CachedRetriever:
    import pickle
    import torch

    if cache_path.exists():
        print(f"\n=== STAGE 0: Loaded cached GPU BGE-M3 + BGE-Reranker hits from {cache_path} (0.05s) ===\n", flush=True)
        return CachedRetriever(pickle.loads(cache_path.read_bytes()))

    print("\n=== STAGE 0: Pre-computing Full Production Hybrid Retrieval (BM25 + BGE-M3 FP16 + BGE-Reranker FP16) on GPU ===", flush=True)
    t0 = time.time()
    cfg = Settings(device="cuda" if torch.cuda.is_available() else "cpu", enable_dense=True, enable_reranker=True)
    ret = HybridRetriever(cfg)
    ret.load()

    cache_map: dict[str, list[RetrievedChunk]] = {}
    for idx, item in enumerate(items, start=1):
        pq = parse_raw_question(item["raw_text"])
        hits = ret.retrieve_for_mcq(pq.question, pq.options, pq.question_type, top_k=10)
        cache_map[pq.question.strip()] = hits
        if idx % 30 == 0 or idx == len(items):
            print(f"  Pre-retrieved {idx}/{len(items)} questions ({time.time()-t0:.1f}s)", flush=True)

    cache_path.write_bytes(pickle.dumps(cache_map))
    # Free 100% GPU VRAM for vLLM!
    del ret
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"=== Stage 0 done in {time.time()-t0:.1f}s! GPU VRAM freed for vLLM. ===\n", flush=True)
    return CachedRetriever(cache_map)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        default="Qwen/Qwen2.5-7B-Instruct-AWQ,Qwen/Qwen3-4B,Qwen/Qwen2.5-3B-Instruct",
        help="Comma-separated <=7B models to compare",
    )
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--out", default=str(ROOT / "data" / "eval" / "tuning_results.json"))
    args = parser.parse_args()

    base_cfg = Settings()
    items = load_all_90_questions(base_cfg)
    hard_items = [x for x in items if x["split"] == "golden_hard"]
    print(f"Loaded {len(items)} total eval questions (10 public + 50 std + {len(hard_items)} hard).", flush=True)

    cached_ret = precompute_gpu_retrieval(items)

    # Phase 1: Compare candidate models on all 90 questions with clean baseline params
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    all_runs = []
    best_model = models[0]
    best_model_acc = -1.0

    for model_name in models:
        proc = None
        try:
            proc = start_vllm_server(model_name, port=args.port)
            cfg = Settings(
                vllm_base_url=f"http://127.0.0.1:{args.port}/v1",
                llm_model=model_name,
                llm_temperature=0.0,
                llm_top_p=0.9,
                llm_repetition_penalty=1.03,
                final_top_k=6,
                enable_guided_json=True,
                confidence_threshold=0.85,
                llm_timeout_sec=90.0,
            )
            solver = OfflineRAGSolver(cached_ret, cfg)  # type: ignore[arg-type]
            res = await eval_dataset(solver, items, use_voting=False, tag=f"[Model] {model_name} (t=0.0, k=6)")
            res["model"] = model_name
            res["phase"] = "model_compare"
            res["params"] = {"temperature": 0.0, "top_p": 0.9, "repetition_penalty": 1.03, "final_top_k": 6, "voting": False}
            all_runs.append(res)
            if res["overall_acc"] > best_model_acc:
                best_model_acc = res["overall_acc"]
                best_model = model_name
        except Exception as e:
            print(f"ERROR evaluating {model_name}: {e}", flush=True)
            all_runs.append({"model": model_name, "phase": "model_compare", "error": str(e)})
        finally:
            if proc is not None:
                stop_vllm_server(proc)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(all_runs, ensure_ascii=False, indent=2), encoding="utf-8")

    # Phase 2: Hyperparameter Grid Search on the WINNING model using the 30 HARD questions
    print(f"\n================ PHASE 2: HYPERPARAMETER TUNING ON WINNER ({best_model}) ================", flush=True)
    param_grid = [
        {"temperature": 0.0, "top_p": 0.9, "repetition_penalty": 1.0, "final_top_k": 4, "voting": False, "conf": 0.0},
        {"temperature": 0.0, "top_p": 0.9, "repetition_penalty": 1.03, "final_top_k": 6, "voting": False, "conf": 0.0},
        {"temperature": 0.0, "top_p": 0.9, "repetition_penalty": 1.03, "final_top_k": 8, "voting": False, "conf": 0.0},
        {"temperature": 0.1, "top_p": 0.85, "repetition_penalty": 1.05, "final_top_k": 6, "voting": False, "conf": 0.0},
        {"temperature": 0.0, "top_p": 0.9, "repetition_penalty": 1.03, "final_top_k": 6, "voting": True, "conf": 0.85},
        {"temperature": 0.0, "top_p": 0.9, "repetition_penalty": 1.03, "final_top_k": 6, "voting": True, "conf": 1.0},
    ]

    proc = None
    best_cfg_run = None
    try:
        proc = start_vllm_server(best_model, port=args.port)
        for p in param_grid:
            cfg = Settings(
                vllm_base_url=f"http://127.0.0.1:{args.port}/v1",
                llm_model=best_model,
                llm_temperature=p["temperature"],
                llm_top_p=p["top_p"],
                llm_repetition_penalty=p["repetition_penalty"],
                final_top_k=p["final_top_k"],
                enable_guided_json=True,
                confidence_threshold=p["conf"],
                llm_timeout_sec=90.0,
            )
            solver = OfflineRAGSolver(cached_ret, cfg)  # type: ignore[arg-type]
            tag = f"[Tune-Hard30] {best_model} t={p['temperature']} top_p={p['top_p']} rep={p['repetition_penalty']} k={p['final_top_k']} vote={p['voting']} conf={p['conf']}"
            res = await eval_dataset(solver, hard_items, use_voting=p["voting"], tag=tag)
            res["model"] = best_model
            res["phase"] = "grid_hard30"
            res["params"] = p
            all_runs.append(res)
            if best_cfg_run is None or (res["overall_acc"], -res["avg_latency_s"]) > (
                best_cfg_run["overall_acc"],
                -best_cfg_run["avg_latency_s"],
            ):
                best_cfg_run = res
            Path(args.out).write_text(json.dumps(all_runs, ensure_ascii=False, indent=2), encoding="utf-8")

        # Phase 3: Final Full 90-question verification with WINNING hyperparameters!
        if best_cfg_run:
            bp = best_cfg_run["params"]
            cfg_win = Settings(
                vllm_base_url=f"http://127.0.0.1:{args.port}/v1",
                llm_model=best_model,
                llm_temperature=bp["temperature"],
                llm_top_p=bp["top_p"],
                llm_repetition_penalty=bp["repetition_penalty"],
                final_top_k=bp["final_top_k"],
                enable_guided_json=True,
                confidence_threshold=bp["conf"],
                llm_timeout_sec=90.0,
            )
            solver_win = OfflineRAGSolver(cached_ret, cfg_win)  # type: ignore[arg-type]
            final_res = await eval_dataset(
                solver_win, items, use_voting=bp["voting"], tag=f"[FINAL-90Q WINNER] {best_model}"
            )
            final_res["model"] = best_model
            final_res["phase"] = "final_winner_90q"
            final_res["params"] = bp
            all_runs.append(final_res)

            # Phase 4: True single-request latency check (concurrency=1 on 15 diverse questions)
            sample_15 = items[:5] + items[10:15] + items[60:65]
            lat_res = await eval_dataset(
                solver_win, sample_15, use_voting=bp["voting"], tag=f"[LATENCY-CONC1-15Q] {best_model}", concurrency=1
            )
            lat_res["model"] = best_model
            lat_res["phase"] = "true_latency_conc1"
            lat_res["params"] = bp
            all_runs.append(lat_res)

            Path(args.out).write_text(json.dumps(all_runs, ensure_ascii=False, indent=2), encoding="utf-8")
            print("\n=== RECOMMENDED PRODUCTION PARAMS (docker-compose.yml) ===", flush=True)
            print(f"LLM_MODEL={best_model}", flush=True)
            print(f"LLM_TEMPERATURE={bp['temperature']}", flush=True)
            print(f"LLM_TOP_P={bp['top_p']}", flush=True)
            print(f"LLM_REPETITION_PENALTY={bp['repetition_penalty']}", flush=True)
            print(f"FINAL_TOP_K={bp['final_top_k']}", flush=True)
            print(f"CONFIDENCE_THRESHOLD={bp['conf']}", flush=True)
            print(f"ENABLE_SELF_CONSISTENCY={int(bp['voting'])}", flush=True)
    finally:
        if proc is not None:
            stop_vllm_server(proc)


if __name__ == "__main__":
    asyncio.run(main())
