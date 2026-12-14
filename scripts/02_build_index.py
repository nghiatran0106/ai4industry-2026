#!/usr/bin/env python3
"""
v2 Index Builder: Builds Parent-Child contextual index (chunks.json + parents.json)
from Colab Pro VLM OCR output (book_ocr_vlm.json, preferred) or Tesseract OCR baseline.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunking import build_chunks_and_parents, save_chunks
from src.config import settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="",
        help="Path to OCR JSON (auto-prefers book_ocr_vlm.json over book_ocr_tesseract.json)",
    )
    parser.add_argument("--curated", default="data/processed/curated_formulas_tables.md")
    parser.add_argument("--out-chunks", default=str(settings.chunks_path))
    parser.add_argument("--max-chars", type=int, default=850)
    parser.add_argument("--overlap", type=int, default=180)
    parser.add_argument("--compute-embeddings", action="store_true")
    parser.add_argument("--embed-model", default=settings.embed_model)
    args = parser.parse_args()

    if args.input:
        in_path = Path(args.input)
    else:
        vlm_path = settings.data_dir / "processed" / "book_ocr_vlm.json"
        tess_path = settings.data_dir / "processed" / "book_ocr_tesseract.json"
        in_path = vlm_path if vlm_path.exists() else tess_path

    if not in_path.exists():
        raise FileNotFoundError(f"OCR JSON not found: {in_path}")

    with open(in_path, "r", encoding="utf-8") as f:
        pages = json.load(f)

    curated_path = Path(args.curated)
    chunks, parents = build_chunks_and_parents(
        pages,
        max_chars=args.max_chars,
        overlap_chars=args.overlap,
        curated_md_path=curated_path if curated_path.exists() else None,
    )

    out_path = Path(args.out_chunks)
    save_chunks(chunks, out_path, parents=parents)
    print(f"Built {len(chunks)} child chunks + {len(parents)} parent pages from {in_path.name} -> {out_path.parent}")

    ch_counts = Counter(c.chapter for c in chunks)
    for ch, cnt in sorted(ch_counts.items()):
        print(f"  - {ch}: {cnt} chunks")

    if args.compute_embeddings:
        import hashlib
        import numpy as np
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Computing dense embeddings with {args.embed_model} on {device}...")
        model = SentenceTransformer(args.embed_model, device=device)
        texts = [c.search_text for c in chunks]
        embs = model.encode(
            texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True
        ).astype(np.float32)
        emb_path = out_path.parent / "embeddings.npy"
        np.save(emb_path, embs)
        chunks_hash = hashlib.sha256(out_path.read_bytes()).hexdigest()[:16]
        emb_path.with_suffix(".sha256").write_text(chunks_hash)
        print(f"Saved embeddings {embs.shape} (hash={chunks_hash}) -> {emb_path}")


if __name__ == "__main__":
    main()
