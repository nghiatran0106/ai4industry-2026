#!/usr/bin/env python3
"""
Merge high-precision VLM OCR pages (formulas, tables, diagrams, noisy pages)
into the full 271-page Tesseract baseline -> data/processed/book_ocr_vlm.json.
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="data/processed/book_ocr_tesseract.json")
    parser.add_argument("--vlm", default="data/processed/book_ocr_vlm_priority.json")
    parser.add_argument("--out", default="data/processed/book_ocr_vlm.json")
    args = parser.parse_args()

    base_pages = json.loads(Path(args.base).read_text(encoding="utf-8"))
    vlm_pages = json.loads(Path(args.vlm).read_text(encoding="utf-8"))
    vlm_map = {int(r["pdf_page"]): r for r in vlm_pages if len((r.get("text") or "").strip()) >= 40}

    merged = []
    replaced = 0
    for rec in sorted(base_pages, key=lambda r: int(r["pdf_page"])):
        p = int(rec["pdf_page"])
        if p in vlm_map:
            new_rec = dict(rec)
            new_rec["text"] = vlm_map[p]["text"]
            new_rec["source"] = vlm_map[p].get("source", "qwen2.5-vl-7b")
            merged.append(new_rec)
            replaced += 1
        else:
            new_rec = dict(rec)
            new_rec["source"] = "tesseract-vie-eng"
            merged.append(new_rec)

    out_path = Path(args.out)
    out_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")

    md_path = out_path.with_suffix(".md")
    with open(md_path, "w", encoding="utf-8") as f:
        for r in merged:
            f.write(f"\n\n<!-- PDF_PAGE: {r['pdf_page']} | SOURCE: {r['source']} -->\n\n")
            f.write(r["text"])

    print(f"Merged {len(merged)} total pages ({replaced} VLM-upgraded + {len(merged) - replaced} Tesseract prose) -> {out_path}")


if __name__ == "__main__":
    main()
