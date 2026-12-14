#!/usr/bin/env python3
"""
Automated Model & Hyperparameter Grid-Search Tuner on Colab Pro GPU (90-Question Suite):
  - 10 Public Sample Questions
  - 50 Standard Golden Questions (data/eval/golden_dataset.json)
  - 30 Hard / Adversarial Golden Questions (data/eval/golden_hard.json)

Tunes:
  1. Model selection (<= 7B): Qwen2.5-7B-Instruct-AWQ vs Qwen3-4B vs Qwen2.5-3B-Instruct
  2. LLM Decoding Hyperparameters: temperature (0.0 / 0.1 / 0.25), top_p (0.85 / 0.95), repetition_penalty (1.0 / 1.05)
  3. RAG & Routing Hyperparameters: final_top_k (4 / 6 / 8), confidence_threshold (0.0 vs 0.85 vs 1.0), guided_json (on/off)

Outputs:
  - data/eval/tuning_results.json (full breakdown by split & category + latency)
  - Best recommended docker-compose.yml environment block!
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.colab_multi_model_eval import SAMPLE_GOLD, eval_dataset, start_vllm_server, stop_vllm_server
from src.app import _load_sample_docx
from src.config import Settings
from src.retriever import HybridRetriever
from src.solver import OfflineRAGSolver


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


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        default="Qwen/Qwen2.5-7B-Instruct-AWQ,Qwen/Qwen3-4B",
        help="Comma-separated <=7B models to compare",
    )
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--out", default=str(ROOT / "data" / "eval" / "tuning_results.json"))
    args = parser.parse_args()

    os.environ["DEVICE"] = os.getenv("RETRIEVER_DEVICE", "cpu")
    base_cfg = Settings()
    ret = HybridRetriever(base_cfg)
    ret.load()

    items = load_all_90_questions(base_cfg)
    hard_items = [x for x in items if x["split"] == "golden_hard"]
    print(f"Loaded {len(items)} total eval questions (10 public + 50 std + {len(hard_items)} hard).", flush=True)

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
                final_top_k=5,
                enable_guided_json=True,
                confidence_threshold=0.85,
                llm_timeout_sec=90.0,
            )
            solver = OfflineRAGSolver(ret, cfg)
            res = await eval_dataset(solver, items, use_voting=False, tag=f"[Model] {model_name} (t=0.0, top_k=5)")
            res["model"] = model_name
            res["params"] = {"temperature": 0.0, "top_p": 0.9, "repetition_penalty": 1.03, "final_top_k": 5, "voting": False}
            all_runs.append(res)
            if res["overall_acc"] > best_model_acc:
                best_model_acc = res["overall_acc"]
                best_model = model_name
        finally:
            if proc is not None:
                stop_vllm_server(proc)
            Path(args.out).write_text(json.dumps(all_runs, ensure_ascii=False, indent=2), encoding="utf-8")

    # Phase 2: Hyperparameter Grid Search on the WINNING model using the 30 HARD questions (fast & sensitive!)
    print(f"\n================ PHASE 2: HYPERPARAMETER TUNING ON WINNER ({best_model}) ================", flush=True)
    param_grid = [
        {"temperature": 0.0, "top_p": 0.9, "repetition_penalty": 1.0, "final_top_k": 4, "voting": False, "conf": 0.0},
        {"temperature": 0.0, "top_p": 0.9, "repetition_penalty": 1.03, "final_top_k": 6, "voting": False, "conf": 0.0},
        {"temperature": 0.1, "top_p": 0.85, "repetition_penalty": 1.05, "final_top_k": 6, "voting": False, "conf": 0.0},
        {"temperature": 0.0, "top_p": 0.9, "repetition_penalty": 1.03, "final_top_k": 6, "voting": True, "conf": 0.85},
        {"temperature": 0.0, "top_p": 0.9, "repetition_penalty": 1.03, "final_top_k": 8, "voting": True, "conf": 1.0},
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
            solver = OfflineRAGSolver(ret, cfg)
            tag = f"[Tune-Hard30] {best_model} t={p['temperature']} top_p={p['top_p']} rep={p['repetition_penalty']} k={p['final_top_k']} vote={p['voting']} conf={p['conf']}"
            res = await eval_dataset(solver, hard_items, use_voting=p["voting"], tag=tag)
            res["model"] = best_model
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
            solver_win = OfflineRAGSolver(ret, cfg_win)
            final_res = await eval_dataset(
                solver_win, items, use_voting=bp["voting"], tag=f"[FINAL-90Q WINNER] {best_model}"
            )
            final_res["model"] = best_model
            final_res["params"] = bp
            all_runs.append(final_res)
            Path(args.out).write_text(json.dumps(all_runs, ensure_ascii=False, indent=2), encoding="utf-8")
            print("\n=== RECOMMENDED PRODUCTION PARAMS (docker-compose.yml) ===")
            print(f"LLM_MODEL={best_model}")
            print(f"LLM_TEMPERATURE={bp['temperature']}")
            print(f"LLM_TOP_P={bp['top_p']}")
            print(f"LLM_REPETITION_PENALTY={bp['repetition_penalty']}")
            print(f"FINAL_TOP_K={bp['final_top_k']}")
            print(f"CONFIDENCE_THRESHOLD={bp['conf']}")
            print(f"ENABLE_SELF_CONSISTENCY={int(bp['voting'])}")
    finally:
        if proc is not None:
            stop_vllm_server(proc)


if __name__ == "__main__":
    asyncio.run(main())
