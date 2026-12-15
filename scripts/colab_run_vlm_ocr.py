#!/usr/bin/env python3
"""
High-precision VLM OCR across all 271 cropped textbook pages using Qwen2.5-VL-7B-Instruct via vLLM.
Produces clean Vietnamese Markdown preserving:
  - Running headers & book page numbers
  - All tables as clean Markdown tables
  - All mathematical formulas & Greek symbols in LaTeX ($T_B = 1/v$, $k = 1/\\sqrt{\\varepsilon}$, CRC polynomials)
  - Concise technical descriptions of diagrams/figures
"""

import argparse
import json
import time
from pathlib import Path

from PIL import Image
from vllm import LLM, SamplingParams

OCR_PROMPT = (
    "Hãy chuyển toàn bộ nội dung trang sách kỹ thuật tiếng Việt trong ảnh sang văn bản Markdown thật chính xác.\n"
    "Quy tắc bắt buộc:\n"
    "1. Giữ nguyên tiêu đề mục, số mục (VD: 2.1, 3.1, 4.6) và số trang ở đầu trang nếu có.\n"
    "2. Mọi công thức toán học, chỉ số trên/dưới, phân số, căn bậc hai và ký hiệu Hy Lạp phải viết bằng LaTeX chính xác "
    "(VD: $T_S = l / (k \\cdot c)$, $k = 1 / \\sqrt{\\varepsilon}$, $T_B = 1/v$, $G = X^{15} + X^{14} + ...$, $\\mu s$, $\\Omega/m$, $\\Delta R$).\n"
    "3. Mọi bảng biểu phải chuyển thành bảng Markdown chuẩn (`| col1 | col2 |`), giữ đúng 100% số liệu từng ô.\n"
    "4. Nếu có hình vẽ/sơ đồ (Hình X.Y), giữ nguyên chú thích hình và Liệt kê ĐẦY ĐỦ toàn bộ các khối/nhãn chữ/mũi tên từ trên xuống dưới trong sơ đồ đặt trong ngoặc `[Sơ đồ: ...]`.\n"
    "5. Đọc đầy đủ 100% từ dòng đầu tiên đến dòng cuối cùng của trang sách, tuyệt đối không dừng sớm hay bỏ sót đoạn cuối trang, không tự bịa kiến thức ngoài trang sách."
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img-dir", default="/content/cropped_pages")
    parser.add_argument("--out-json", default="/content/book_ocr_vlm.json")
    parser.add_argument("--model", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=1800)
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--pages", default="", help="Optional comma-separated pdf pages to test")
    args = parser.parse_args()

    import torch
    major, _ = torch.cuda.get_device_capability() if torch.cuda.is_available() else (8, 0)
    if args.model == "auto":
        if major >= 8:
            model_name = "Qwen/Qwen2.5-VL-7B-Instruct"
            dtype = "bfloat16"
            quant = None
        else:
            model_name = "Qwen/Qwen2.5-VL-7B-Instruct-AWQ"
            dtype = "half"
            quant = "awq_marlin"
    else:
        model_name = args.model
        dtype = "bfloat16" if major >= 8 else "half"
        quant = "awq_marlin" if ("awq" in model_name.lower() and major >= 8) else ("awq" if "awq" in model_name.lower() else None)

    img_dir = Path(args.img_dir)
    out_json = Path(args.out_json)

    done_map: dict[int, dict] = {}
    if out_json.exists():
        for rec in json.loads(out_json.read_text(encoding="utf-8")):
            done_map[int(rec["pdf_page"])] = rec
    print(f"Found {len(done_map)} already completed pages.")

    img_files = sorted(img_dir.glob("page_*.png"))
    if not img_files:
        img_files = sorted(img_dir.glob("page_*.webp"))
    if not img_files:
        img_files = sorted(img_dir.rglob("page_*.png")) or sorted(img_dir.rglob("page_*.webp"))
    print(f"Total cropped page images found: {len(img_files)}")

    selected = set(int(x) for x in args.pages.split(",") if x.strip()) if args.pages else None
    todo = []
    for p in img_files:
        page_num = int(p.stem.split("_")[-1])
        if selected is not None and page_num not in selected:
            continue
        if page_num not in done_map:
            todo.append((page_num, p))

    if not todo:
        print("All pages already processed!")
        return

    t0 = time.time()
    print(f"Loading {model_name} (dtype={dtype}, quant={quant}) via vLLM...")
    llm_kwargs = dict(
        model=model_name,
        dtype=dtype,
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        limit_mm_per_prompt={"image": 1, "video": 0},
        enforce_eager=(major < 8),
    )
    if quant:
        llm_kwargs["quantization"] = "awq" if major < 8 else quant
    llm = LLM(**llm_kwargs)
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, repetition_penalty=1.08)
    print(f"Model loaded in {time.time() - t0:.1f}s. Processing {len(todo)} pages in batches of {args.batch_size}...")

    t_run = time.time()
    for i in range(0, len(todo), args.batch_size):
        batch = todo[i : i + args.batch_size]
        prompts = []
        for page_num, p in batch:
            img = Image.open(p).convert("RGB")
            # Resize slightly if very tall to keep vision tokens fast & crisp
            w, h = img.size
            if max(w, h) > args.max_side:
                scale = args.max_side / max(w, h)
                img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
            prompts.append(
                {
                    "prompt": (
                        "<|im_start|>system\nYou are an exact Vietnamese engineering textbook OCR assistant.<|im_end|>\n"
                        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
                        + OCR_PROMPT
                        + "<|im_end|>\n"
                        "<|im_start|>assistant\n"
                    ),
                    "multi_modal_data": {"image": img},
                }
            )
        outputs = llm.generate(prompts, sampling_params=sampling, use_tqdm=False)
        for (page_num, _), out in zip(batch, outputs):
            done_map[page_num] = {
                "pdf_page": page_num,
                "source": model_name,
                "text": out.outputs[0].text.strip(),
            }

        ordered = [done_map[k] for k in sorted(done_map.keys())]
        out_json.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")
        elapsed = time.time() - t_run
        done_cnt = len(done_map)
        rate = (i + len(batch)) / max(elapsed, 0.1)
        eta = (len(todo) - (i + len(batch))) / max(rate, 0.01)
        print(
            f"  [{done_cnt}/{len(img_files)}] batch done | elapsed={elapsed:.1f}s | "
            f"speed={rate:.2f} pages/s | ETA={eta:.0f}s",
            flush=True,
        )

    # Also write readable Markdown
    md_path = out_json.with_suffix(".md")
    ordered = [done_map[k] for k in sorted(done_map.keys())]
    with open(md_path, "w", encoding="utf-8") as f:
        for r in ordered:
            f.write(f"\n\n<!-- PDF_PAGE: {r['pdf_page']} -->\n\n")
            f.write(r["text"])
    print(f"DONE! Total pages={len(ordered)}, elapsed={time.time() - t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
