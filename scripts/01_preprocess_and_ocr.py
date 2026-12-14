#!/usr/bin/env python3
"""
Step 1 & 2: Render scanned PDF pages, auto-crop scanner borders & adjacent-page bleed,
and run multi-threaded Tesseract OCR (vie+eng) to build the v1 knowledge base.

Usage:
    python scripts/01_preprocess_and_ocr.py --pdf /path/to/Data-AI4I-Hackathon.pdf --dpi 250
    python scripts/01_preprocess_and_ocr.py --pdf /path/to/Data-AI4I-Hackathon.pdf --pages 1,4,10,25,40,120,181 --no-ocr
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image


def crop_scanned_page(img: Image.Image, page_num: int) -> tuple[Image.Image, dict]:
    """
    Detect and crop out black scanner margins and adjacent-page gutter bleed.
    The 2006 scan of 'Giao trinh Mang truyen thong cong nghiep' has two page layouts:
      - Type A (right-hand book page): left ~22-26% contains bleed-over from left page.
      - Type B (left-hand book page): left ~14-24% is solid black scanner margin.
    Both types have a thick black top bar (~0-14% height) and empty white/border below ~70% height.
    """
    gray = img.convert("L")
    arr = np.array(gray)
    h, w = arr.shape

    # Special case: cover page (page 1)
    if page_num == 1:
        row_white = (arr > 180).mean(axis=1)
        ys = np.where(row_white > 0.25)[0]
        y0 = max(0, int(ys[0]) if len(ys) else int(0.05 * h))
        y1 = min(h, int(ys[-1]) if len(ys) else int(0.85 * h))
        col_white = (arr[y0:y1, :] > 180).mean(axis=0)
        xs = np.where(col_white > 0.25)[0]
        x0 = max(0, int(xs[0]) if len(xs) else int(0.05 * w))
        x1 = min(w, int(xs[-1]) if len(xs) else int(0.95 * w))
        return gray.crop((x0, y0, x1, y1)), {"type": "cover", "box": [x0, y0, x1, y1]}

    # 1. Detect vertical paper bounds [y0, y1]
    # Look at the central horizontal strip x in [0.32*w, 0.88*w] to avoid left/right edge noise
    center_strip = arr[:, int(0.32 * w) : int(0.88 * w)]
    row_white = (center_strip > 180).mean(axis=1)

    # Top of white paper: find the LAST solid black scanner row in [0, 0.175*h] where row_white < 0.45
    top_dark = np.where(row_white[: int(0.175 * h)] < 0.45)[0]
    if len(top_dark) > 0:
        y0 = int(top_dark[-1]) + int(0.008 * h)
    else:
        y0 = int(0.145 * h)
    y0 = max(int(0.10 * h), min(y0, int(0.178 * h)))

    # Bottom of paper: the scanned book page always ends around 0.685-0.71*h.
    # Search from 0.66*h to 0.75*h for a horizontal black border (<0.50 white); otherwise keep 0.705*h.
    y1 = int(0.705 * h)
    dark_bottom = np.where(row_white[int(0.66 * h) : int(0.75 * h)] < 0.50)[0]
    if len(dark_bottom) > 0:
        y1 = int(0.66 * h) + int(dark_bottom[0]) - int(0.004 * h)
    y1 = max(int(0.675 * h), min(y1, int(0.72 * h)))

    # 2. Classify Type A (left bleed) vs Type B (left black scanner bar)
    sub = arr[y0:y1, :]
    left_band_white = (sub[:, : int(0.14 * w)] > 180).mean()

    if left_band_white > 0.52:
        # Type A: Right-hand book page with adjacent-page bleed on the left (x in [0, ~0.25*w])
        page_type = "A_bleed_left"
        search_x0 = int(0.18 * w)
        search_x1 = int(0.30 * w)
        col_ink = (sub[:, search_x0:search_x1] < 160).mean(axis=0)
        kernel = np.ones(max(5, int(0.012 * w))) / max(5, int(0.012 * w))
        smooth_ink = np.convolve(col_ink, kernel, mode="same")
        offset = int(0.22 * w) - search_x0
        sub_smooth = smooth_ink[offset:]
        clean_cols = np.where(sub_smooth < 0.008)[0]
        if len(clean_cols) > 0:
            x0 = int(0.22 * w) + int(clean_cols[len(clean_cols) // 2])
        else:
            x0 = int(0.22 * w) + int(np.argmin(sub_smooth))
        x0 = max(int(0.215 * w), min(x0, int(0.280 * w)))
    else:
        # Type B: Left-hand book page with solid black bar on the left (x in [0, ~0.15-0.24*w])
        page_type = "B_black_left"
        col_white = (sub[:, : int(0.30 * w)] > 180).mean(axis=0)
        dark_cols = np.where(col_white[: int(0.26 * w)] < 0.85)[0]
        if len(dark_cols) > 0:
            x0 = int(dark_cols[-1]) + int(0.010 * w)
        else:
            x0 = int(0.18 * w)
        x0 = max(int(0.15 * w), min(x0, int(0.275 * w)))

    # 3. Right border: only strip scanner black bar at extreme right (>0.955*w) so text is NEVER clipped
    right_white = (sub[:, int(0.955 * w) :] > 180).mean(axis=0)
    dark_right = np.where(right_white < 0.70)[0]
    if len(dark_right) > 0:
        x1 = int(0.955 * w) + int(dark_right[0]) - int(0.003 * w)
    else:
        x1 = int(0.99 * w)
    x1 = max(int(0.955 * w), min(x1, w))

    cropped = gray.crop((x0, y0, x1, y1))
    return cropped, {
        "type": page_type,
        "left_white": round(float(left_band_white), 3),
        "box": [x0, y0, x1, y1],
        "orig_size": [w, h],
        "crop_size": list(cropped.size),
    }


def process_single_page(args_tuple):
    pdf_path, page_num, dpi, raw_dir, cropped_dir, ocr_dir, run_ocr, keep_raw = args_tuple
    prefix = os.path.join(raw_dir, f"raw_{page_num:03d}")
    subprocess.run(
        ["pdftoppm", "-png", "-r", str(dpi), "-f", str(page_num), "-l", str(page_num), pdf_path, prefix],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    # Find generated png
    matches = list(Path(raw_dir).glob(f"raw_{page_num:03d}*.png"))
    if not matches:
        raise FileNotFoundError(f"pdftoppm produced no file for page {page_num}")
    raw_file = matches[0]

    with Image.open(raw_file) as img:
        cropped, meta = crop_scanned_page(img, page_num)

    cropped_path = os.path.join(cropped_dir, f"page_{page_num:03d}.png")
    cropped.save(cropped_path, optimize=True)

    if not keep_raw:
        raw_file.unlink(missing_ok=True)

    text = ""
    if run_ocr:
        ocr_base = os.path.join(ocr_dir, f"page_{page_num:03d}")
        env = os.environ.copy()
        env["OMP_THREAD_LIMIT"] = "1"
        subprocess.run(
            ["tesseract", cropped_path, ocr_base, "-l", "vie+eng", "--oem", "3", "--psm", "6"],
            check=True,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        txt_file = ocr_base + ".txt"
        text = Path(txt_file).read_text(encoding="utf-8", errors="ignore").strip()

    return {
        "pdf_page": page_num,
        "cropped_path": cropped_path,
        "meta": meta,
        "text": text,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, help="Path to scanned PDF")
    parser.add_argument("--out-dir", default="data", help="Output base data directory")
    parser.add_argument("--dpi", type=int, default=250, help="Render DPI")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--pages", default="", help="Comma-separated page numbers (1-indexed) for testing")
    parser.add_argument("--no-ocr", action="store_true", help="Skip Tesseract OCR")
    parser.add_argument("--keep-raw", action="store_true", help="Keep uncropped raw PNGs")
    args = parser.parse_args()

    # Get total page count via pdfinfo
    info = subprocess.check_output(["pdfinfo", args.pdf], text=True)
    m = re.search(r"Pages:\s+(\d+)", info)
    total_pages = int(m.group(1)) if m else 271

    if args.pages:
        page_list = [int(p.strip()) for p in args.pages.split(",") if p.strip()]
    else:
        page_list = list(range(1, total_pages + 1))

    raw_dir = os.path.join(args.out_dir, "raw_pages")
    cropped_dir = os.path.join(args.out_dir, "cropped_pages")
    ocr_dir = os.path.join(args.out_dir, "ocr_pages")
    proc_dir = os.path.join(args.out_dir, "processed")
    for d in [raw_dir, cropped_dir, ocr_dir, proc_dir]:
        os.makedirs(d, exist_ok=True)

    t0 = time.time()
    print(f"Processing {len(page_list)} pages from {args.pdf} at {args.dpi} DPI with {args.workers} workers...")

    tasks = [
        (args.pdf, p, args.dpi, raw_dir, cropped_dir, ocr_dir, not args.no_ocr, args.keep_raw)
        for p in page_list
    ]

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_single_page, t): t[1] for t in tasks}
        done = 0
        for fut in as_completed(futs):
            p = futs[fut]
            res = fut.result()
            results.append(res)
            done += 1
            if done % 25 == 0 or done == len(page_list):
                elapsed = time.time() - t0
                print(f"  [{done}/{len(page_list)}] elapsed={elapsed:.1f}s (last page={p}, type={res['meta']['type']}, chars={len(res['text'])})")

    results.sort(key=lambda r: r["pdf_page"])

    if not args.pages:
        json_path = os.path.join(proc_dir, "book_ocr_tesseract.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        md_path = os.path.join(proc_dir, "book_ocr_tesseract.md")
        with open(md_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(f"\n\n<!-- PDF_PAGE: {r['pdf_page']} -->\n\n")
                f.write(r["text"])
        print(f"Saved {json_path} and {md_path} in {time.time() - t0:.1f}s.")
    else:
        for r in results:
            print(f"Page {r['pdf_page']}: {r['meta']}")


if __name__ == "__main__":
    main()
