"""
Structure-aware textbook cleaning & contextual chunking for
'Giao trinh Mang truyen thong cong nghiep' (Hoang Minh Son, 2006 - 271 pages).

Supports both v1 Tesseract OCR JSON and upgraded Colab Pro VLM Markdown/JSON seamlessly.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path


CHAPTER_MAP = {
    1: "Chương 1: Mở đầu",
    2: "Chương 2: Cơ sở kỹ thuật",
    3: "Chương 3: Thành phần hệ thống mạng",
    4: "Chương 4: Các hệ thống bus tiêu biểu",
    5: "Chương 5: Tích hợp hệ thống",
}


@dataclass
class Chunk:
    chunk_id: str
    pdf_page: int
    book_page: str
    chapter: str
    section: str
    text: str
    context_header: str
    search_text: str


def strip_accents(text: str) -> str:
    """Fold Vietnamese diacritics to ASCII for robust OCR-tolerant matching."""
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def clean_ocr_page_text(raw: str) -> str:
    """Lightly normalize OCR artifacts while strictly preserving numbers, formulas, and terms."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    # Remove isolated garbage single-char lines at page boundaries
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        s = line.strip()
        if not s:
            cleaned_lines.append("")
            continue
        # Skip pure scanner artifact noise lines (e.g. single punctuation or stray '|'/'i')
        if len(s) == 1 and s in {"|", "!", "~", "-", "_", ".", ",", "`", "'", '"', "\\", "/"}:
            continue
        cleaned_lines.append(s)
    text = "\n".join(cleaned_lines)
    # Collapse 3+ blank lines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Fix common hyphenated line wraps in Vietnamese/English technical terms (only when clearly split)
    text = re.sub(r"([a-zA-ZÀ-ỹ])-\n([a-zà-ỹ])", r"\1\2", text)
    return text.strip()


def _canonicalize_chapter(raw: str, fallback: str) -> str:
    folded = strip_accents(raw).lower()
    m = re.search(r"chuong\s*([1-5])", folded)
    if m:
        return CHAPTER_MAP[int(m.group(1))]
    if "mo dau" in folded and "chuong" in folded:
        return CHAPTER_MAP[1]
    if "co so" in folded and "thuat" in folded:
        return CHAPTER_MAP[2]
    if "thanh phan" in folded:
        return CHAPTER_MAP[3]
    if "bus tieu bieu" in folded:
        return CHAPTER_MAP[4]
    if "tich hop" in folded:
        return CHAPTER_MAP[5]
    return fallback


def extract_running_header(text: str, pdf_page: int, prev_chapter: str, prev_section: str) -> tuple[str, str, str, str]:
    """
    Detect book page number, chapter, and section from top lines of a page.
    Returns (book_page, chapter, section, body_text).
    """
    lines = text.split("\n")
    book_page = str(max(1, pdf_page - 15)) if pdf_page >= 16 else f"i-{pdf_page}"
    chapter = prev_chapter
    section = prev_section

    # Inspect first 4 non-empty lines for header / chapter / section markers
    non_empty_idx = [i for i, l in enumerate(lines) if l.strip()][:5]
    header_idx_to_strip = None

    for idx in non_empty_idx[:2]:
        line = lines[idx].strip()

        # Pattern 1: "166 Chương 4: Các hệ thống bus tiêu biểu" or "10 Mạng truyền thông công nghiệp"
        m_left = re.match(r"^(\d{1,3})\s+(.{6,})$", line)
        if m_left and int(m_left.group(1)) <= 265:
            book_page = m_left.group(1)
            hdr = m_left.group(2).strip()
            if "chuong" in strip_accents(hdr).lower():
                chapter = _canonicalize_chapter(hdr, chapter)
            elif re.match(r"^[1-5]\.\d+", hdr):
                section = re.sub(r"\s+\d{1,3}$", "", hdr).strip()
                chapter = CHAPTER_MAP.get(int(section[0]), chapter)
            header_idx_to_strip = idx
            break

        # Pattern 2: "3.1 Phương tiện truyền dẫn 105" or "2.2 Chế độ truyền tải 25"
        m_right = re.match(r"^(.{6,}?)\s+(\d{1,3})$", line)
        if m_right and int(m_right.group(2)) <= 265:
            book_page = m_right.group(2)
            hdr = m_right.group(1).strip()
            if "chuong" in strip_accents(hdr).lower():
                chapter = _canonicalize_chapter(hdr, chapter)
            elif re.match(r"^[1-5]\.\d+", hdr):
                section = hdr
                chapter = CHAPTER_MAP.get(int(section[0]), chapter)
            header_idx_to_strip = idx
            break

    # Also scan full page for explicit Chapter / Section headings
    for line in lines:
        s = line.strip()
        folded = strip_accents(s).lower()
        if "chuong" in folded and len(s) < 95:
            chapter = _canonicalize_chapter(s, chapter)
        m_sec = re.match(r"^([1-5]\.\d+(?:\.\d+)?)\s+([A-ZÀ-Ỹa-zà-ỹ0-9].{2,80})$", s)
        if m_sec and len(s) < 95:
            sec_num = m_sec.group(1)
            ch_num = int(sec_num.split(".")[0])
            if ch_num in CHAPTER_MAP:
                chapter = CHAPTER_MAP[ch_num]
            section = f"{sec_num} {re.sub(r'\s+\d{1,3}$', '', m_sec.group(2).strip())}"

    if header_idx_to_strip is not None:
        body_lines = lines[:header_idx_to_strip] + lines[header_idx_to_strip + 1 :]
        body_text = "\n".join(body_lines).strip()
    else:
        body_text = text

    return book_page, chapter, section, body_text


def split_paragraphs_with_overlap(text: str, max_chars: int = 950, overlap_chars: int = 200) -> list[str]:
    """
    Split text into coherent chunks preserving paragraphs and tables whenever possible.
    """
    if len(text) <= max_chars:
        return [text] if text.strip() else []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        # If a single paragraph is very long (e.g. dense page without blank lines), split by lines/sentences
        if len(para) > max_chars:
            if current.strip():
                chunks.append(current.strip())
                current = ""
            lines = para.split("\n")
            buf = ""
            for ln in lines:
                if len(buf) + len(ln) + 1 <= max_chars:
                    buf = (buf + "\n" + ln).strip() if buf else ln
                else:
                    if buf:
                        chunks.append(buf)
                        tail = buf[-overlap_chars:] if overlap_chars > 0 else ""
                        buf = (tail + "\n" + ln).strip()
                    else:
                        # Extremely long single line: hard window split
                        for i in range(0, len(ln), max_chars - overlap_chars):
                            chunks.append(ln[i : i + max_chars].strip())
                        buf = ""
            if buf:
                current = buf
            continue

        if not current:
            current = para
        elif len(current) + len(para) + 2 <= max_chars:
            current = current + "\n\n" + para
        else:
            chunks.append(current.strip())
            tail = current[-overlap_chars:].strip() if overlap_chars > 0 else ""
            # Start overlap cleanly on a word/line boundary
            if tail and " " in tail:
                tail = tail[tail.find(" ") + 1 :]
            current = (tail + "\n\n" + para).strip() if tail else para

    if current.strip():
        chunks.append(current.strip())

    return chunks


def build_chunks_from_pages(
    pages: list[dict],
    max_chars: int = 950,
    overlap_chars: int = 200,
    curated_md_path: Path | None = None,
) -> list[Chunk]:
    """Convert OCR/VLM page records into structure-aware contextual chunks."""
    chunks: list[Chunk] = []
    cur_chapter = "Mở đầu / Mục lục"
    cur_section = ""

    # Track across pages so multi-page continuity is preserved
    for rec in sorted(pages, key=lambda r: r["pdf_page"]):
        pdf_page = int(rec["pdf_page"])
        raw_text = rec.get("text", "") or ""
        cleaned = clean_ocr_page_text(raw_text)
        if len(cleaned) < 25:
            continue

        book_page, cur_chapter, cur_section, body = extract_running_header(
            cleaned, pdf_page, cur_chapter, cur_section
        )
        if len(body) < 25:
            continue

        # Also update section dynamically per sub-chunk if a new heading appears mid-page
        parts = split_paragraphs_with_overlap(body, max_chars=max_chars, overlap_chars=overlap_chars)
        for idx, part in enumerate(parts):
            # Check if this chunk starts a new numbered section
            for ln in part.split("\n")[:4]:
                m_sec = re.match(r"^([1-5]\.\d+(?:\.\d+)?)\s+([A-ZÀ-Ỹa-zà-ỹ0-9].{2,80})$", ln.strip())
                if m_sec and len(ln.strip()) < 95:
                    ch_num = int(m_sec.group(1).split(".")[0])
                    if ch_num in CHAPTER_MAP:
                        cur_chapter = CHAPTER_MAP[ch_num]
                    cur_section = f"{m_sec.group(1)} {m_sec.group(2).strip()}"
                    break

            header = f"[{cur_chapter}"
            if cur_section:
                header += f" | {cur_section}"
            header += f" | Trang sách {book_page} (PDF {pdf_page})]"

            chunks.append(
                Chunk(
                    chunk_id=f"p{pdf_page:03d}_c{idx:02d}",
                    pdf_page=pdf_page,
                    book_page=book_page,
                    chapter=cur_chapter,
                    section=cur_section,
                    text=part,
                    context_header=header,
                    search_text=f"{header}\n{part}",
                )
            )

    # Optionally include curated high-precision tables & formulas extracted from the textbook
    if curated_md_path and curated_md_path.exists():
        md_text = curated_md_path.read_text(encoding="utf-8")
        sections = [s.strip() for s in re.split(r"\n---\n", md_text) if s.strip()]
        for i, sec in enumerate(sections):
            first_line = sec.splitlines()[0].lstrip("# ").strip()
            header = f"[Tổng hợp công thức & bảng chuẩn từ giáo trình | {first_line}]"
            chunks.append(
                Chunk(
                    chunk_id=f"curated_{i:03d}",
                    pdf_page=0,
                    book_page="Tổng hợp",
                    chapter="Công thức & Bảng chuẩn",
                    section=first_line,
                    text=sec,
                    context_header=header,
                    search_text=f"{header}\n{sec}",
                )
            )

    return chunks


def save_chunks(chunks: list[Chunk], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump([asdict(c) for c in chunks], f, ensure_ascii=False, indent=2)


def load_chunks(path: Path) -> list[Chunk]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [Chunk(**item) for item in raw]
