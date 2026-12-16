"""
v2 Structure-aware textbook cleaning, table-safe chunking, and Parent-Child hierarchy
for 'Giao trinh Mang truyen thong cong nghiep' (Hoang Minh Son, 2006 - 271 pages).

Supports both Colab Pro VLM Markdown JSON (Qwen2.5-VL-7B, preferred) and Tesseract OCR JSON.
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
    parent_id: str = ""
    line_start: int = 1
    line_end: int = 1
    total_lines: int = 1


def strip_accents(text: str) -> str:
    """Fold Vietnamese diacritics to ASCII for robust OCR-tolerant matching."""
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _merge_split_table_rows(lines: list[str]) -> list[str]:
    """Merge multi-line wrapped Markdown table row labels (e.g. col0 continuation with empty trailing cells)."""
    out: list[str] = []
    for line in lines:
        if (
            out
            and line.startswith("|")
            and line.endswith("|")
            and out[-1].startswith("|")
            and out[-1].endswith("|")
            and not re.match(r"^\|\s*[-:]+", out[-1])
        ):
            cells = [c.strip() for c in line.strip("|").split("|")]
            prev_cells = [c.strip() for c in out[-1].strip("|").split("|")]
            if (
                len(cells) >= 3
                and len(cells) == len(prev_cells)
                and cells[0]
                and cells[0][0].islower()
                and all(c == "" for c in cells[1:])
            ):
                prev_cells[0] = f"{prev_cells[0]} ({cells[0]})"
                out[-1] = "| " + " | ".join(prev_cells) + " |"
                continue
        out.append(line)
    return out


def clean_ocr_page_text(raw: str) -> str:
    """Normalize OCR/VLM output while strictly preserving Markdown tables, LaTeX, numbers, and terms."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n").strip()
    # Strip outer ```markdown fences if VLM wrapped the whole page
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        s = line.strip()
        if not s:
            cleaned_lines.append("")
            continue
        if len(s) == 1 and s in {"|", "!", "~", "-", "_", ".", ",", "`", "'", '"', "\\", "/"}:
            continue
        cleaned_lines.append(s)
    cleaned_lines = _merge_split_table_rows(cleaned_lines)
    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"([a-zA-ZÀ-ỹ])-\n([a-zà-ỹ])", r"\1\2", text)
    return text.strip()


def _canonicalize_chapter(raw: str, fallback: str) -> str:
    clean = re.sub(r"[#*_`]+", "", raw).strip()
    folded = strip_accents(clean).lower()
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
    Detect book page number, chapter, and section from top lines of a page (Tesseract or VLM Markdown).
    Returns (book_page, chapter, section, body_text).
    """
    lines = text.split("\n")
    book_page = str(max(1, pdf_page - 15)) if pdf_page >= 16 else f"i-{pdf_page}"
    chapter = prev_chapter
    section = prev_section

    non_empty_idx = [i for i, l in enumerate(lines) if l.strip()][:5]
    header_idx_to_strip = None

    for idx in non_empty_idx[:2]:
        raw_line = lines[idx].strip()
        line = re.sub(r"^[#*_`\s]+|[#*_`\s]+$", "", raw_line)

        # Pattern 1: "166 Chương 4: Các hệ thống bus tiêu biểu"
        m_left = re.match(r"^(\d{1,3})\s+(.{5,})$", line)
        if m_left and int(m_left.group(1)) <= 265 and not line.startswith("|"):
            book_page = m_left.group(1)
            hdr = m_left.group(2).strip()
            if "chuong" in strip_accents(hdr).lower():
                chapter = _canonicalize_chapter(hdr, chapter)
            elif re.match(r"^[1-5]\.\d+", hdr):
                section = re.sub(r"\s+\d{1,3}$", "", hdr).strip()
                chapter = CHAPTER_MAP.get(int(section[0]), chapter)
            header_idx_to_strip = idx
            break

        # Pattern 2: "3.1 Phương tiện truyền dẫn 105"
        m_right = re.match(r"^(.{5,}?)\s+(\d{1,3})$", line)
        if m_right and int(m_right.group(2)) <= 265 and not line.startswith("|"):
            book_page = m_right.group(2)
            hdr = m_right.group(1).strip()
            if "chuong" in strip_accents(hdr).lower():
                chapter = _canonicalize_chapter(hdr, chapter)
            elif re.match(r"^[1-5]\.\d+", hdr):
                section = hdr
                chapter = CHAPTER_MAP.get(int(section[0]), chapter)
            header_idx_to_strip = idx
            break

    # Scan full page for explicit Chapter / Section headings (Markdown or plain text)
    for raw_line in lines:
        s = re.sub(r"^[#*_`\s]+|[#*_`\s]+$", "", raw_line.strip())
        if not s or s.startswith("|"):
            continue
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


def _split_blocks_preserving_tables(text: str) -> list[str]:
    """Split into paragraphs while keeping entire Markdown tables & LaTeX display blocks atomic."""
    lines = text.split("\n")
    blocks: list[str] = []
    buf: list[str] = []
    in_table = False

    def flush():
        nonlocal buf
        joined = "\n".join(buf).strip()
        if joined:
            blocks.append(joined)
        buf = []

    for ln in lines:
        stripped = ln.strip()
        is_table_row = stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2
        if is_table_row:
            if not in_table and buf:
                # Keep table caption line directly attached to the table if immediately preceding
                if len(buf) == 1 and re.search(r"b[ảa]ng\s+\d", buf[0], re.I):
                    pass
                else:
                    flush()
            in_table = True
            buf.append(ln)
        else:
            if in_table:
                flush()
                in_table = False
            if not stripped:
                flush()
            else:
                buf.append(ln)
    flush()
    return blocks


def split_paragraphs_with_overlap(text: str, max_chars: int = 850, overlap_chars: int = 180) -> list[str]:
    """Split text into child chunks preserving paragraphs and keeping Markdown tables intact."""
    if len(text) <= max_chars:
        return [text] if text.strip() else []

    blocks = _split_blocks_preserving_tables(text)
    chunks: list[str] = []
    current = ""

    for blk in blocks:
        is_table = "\n|" in blk or blk.startswith("|")
        # Never split an atomic Markdown table even if slightly > max_chars (up to 2200 chars)
        if is_table and len(blk) <= 2200:
            if current and len(current) + len(blk) + 2 <= max_chars + 350:
                current = current + "\n\n" + blk
            else:
                if current.strip():
                    chunks.append(current.strip())
                current = blk
            continue

        if len(blk) > max_chars:
            if current.strip():
                chunks.append(current.strip())
                current = ""
            lines = blk.split("\n")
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
                        for i in range(0, len(ln), max_chars - overlap_chars):
                            chunks.append(ln[i : i + max_chars].strip())
                        buf = ""
            if buf:
                current = buf
            continue

        if not current:
            current = blk
        elif len(current) + len(blk) + 2 <= max_chars:
            current = current + "\n\n" + blk
        else:
            chunks.append(current.strip())
            tail = current[-overlap_chars:].strip() if overlap_chars > 0 else ""
            if tail and " " in tail:
                tail = tail[tail.find(" ") + 1 :]
            current = (tail + "\n\n" + blk).strip() if tail else blk

    if current.strip():
        chunks.append(current.strip())

    return chunks


def _is_non_content_page(pdf_page: int, cleaned: str) -> bool:
    """Exclude front-matter TOC/List-of-Figures/Preface and back-of-book keyword index from RAG chunks."""
    if pdf_page <= 15:
        return True
    head = strip_accents(cleaned[:180]).lower()
    if any(k in head for k in ("muc luc", "danh muc hinh ve", "danh muc thuat ngu", "loi noi dau")):
        return True
    # Detect back-of-book index pages where most non-empty lines end with page numbers (e.g. "Manchester, 78, 82")
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if len(lines) >= 12:
        index_like = sum(1 for ln in lines if re.search(r",\s*\d{1,3}(?:\s*,\s*\d{1,3})*\s*$", ln))
        if index_like / len(lines) >= 0.45:
            return True
    return False


def build_chunks_and_parents(
    pages: list[dict],
    max_chars: int = 850,
    overlap_chars: int = 180,
    curated_md_path: Path | None = None,
) -> tuple[list[Chunk], dict[str, dict]]:
    """
    Build Parent-Child contextual index:
      - Filters out non-content front-matter TOC/List-of-Figures & back-of-book keyword index pages
      - Child chunks (~850 chars) for sharp BM25 + BGE-M3 + Reranker matching
      - Parent records (full cleaned page + header) for rich formula/table expansion at inference time
    """
    chunks: list[Chunk] = []
    parents: dict[str, dict] = {}
    cur_chapter = "Chương 1: Mở đầu"
    cur_section = ""

    for rec in sorted(pages, key=lambda r: r["pdf_page"]):
        pdf_page = int(rec["pdf_page"])
        raw_text = rec.get("text", "") or ""
        cleaned = clean_ocr_page_text(raw_text)
        if len(cleaned) < 25:
            continue

        if _is_non_content_page(pdf_page, cleaned):
            continue

        book_page, cur_chapter, cur_section, body = extract_running_header(
            cleaned, pdf_page, cur_chapter, cur_section
        )
        if len(body) < 25:
            continue

        parent_id = f"page_{pdf_page:03d}"
        page_header = f"[{cur_chapter}"
        if cur_section:
            page_header += f" | {cur_section}"
        page_header += f" | Trang sách {book_page} (PDF {pdf_page})]"

        parents[parent_id] = {
            "parent_id": parent_id,
            "pdf_page": pdf_page,
            "book_page": book_page,
            "chapter": cur_chapter,
            "section": cur_section,
            "context_header": page_header,
            "text": body,
        }

        body_lines = [ln for ln in body.splitlines() if ln.strip()]
        total_lines = max(1, len(body_lines))

        parts = split_paragraphs_with_overlap(body, max_chars=max_chars, overlap_chars=overlap_chars)
        search_cursor = 0
        for idx, part in enumerate(parts):
            for raw_ln in part.split("\n")[:4]:
                ln = re.sub(r"^[#*_`\s]+|[#*_`\s]+$", "", raw_ln.strip())
                m_sec = re.match(r"^([1-5]\.\d+(?:\.\d+)?)\s+([A-ZÀ-Ỹa-zà-ỹ0-9].{2,80})$", ln)
                if m_sec and len(ln) < 95:
                    ch_num = int(m_sec.group(1).split(".")[0])
                    if ch_num in CHAPTER_MAP:
                        cur_chapter = CHAPTER_MAP[ch_num]
                    cur_section = f"{m_sec.group(1)} {re.sub(r'\s+\d{1,3}$', '', m_sec.group(2).strip())}"
                    break

            # Locate exact line range [line_start, line_end] within the page body
            part_lines = [ln.strip() for ln in part.splitlines() if ln.strip()]
            first_key = part_lines[0][:40] if part_lines else ""
            l_start = search_cursor + 1
            if first_key:
                for li in range(max(0, search_cursor - 4), len(body_lines)):
                    if first_key in body_lines[li] or body_lines[li][:35] in part:
                        l_start = li + 1
                        break
            l_end = min(total_lines, l_start + max(1, len(part_lines)) - 1)
            search_cursor = max(search_cursor, l_end - 2)

            header = f"[{cur_chapter}"
            if cur_section:
                header += f" | {cur_section}"
            header += f" | Trang sách {book_page} · Dòng {l_start}-{l_end}/{total_lines} (PDF {pdf_page})]"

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
                    parent_id=parent_id,
                    line_start=l_start,
                    line_end=l_end,
                    total_lines=total_lines,
                )
            )

    if curated_md_path and curated_md_path.exists():
        md_text = curated_md_path.read_text(encoding="utf-8")
        sections = [s.strip() for s in re.split(r"\n---\n", md_text) if s.strip()]
        for i, sec in enumerate(sections):
            first_line = sec.splitlines()[0].lstrip("# ").strip()
            header = f"[Tổng hợp công thức & bảng chuẩn từ giáo trình | {first_line}]"
            pid = f"curated_{i:03d}"
            parents[pid] = {
                "parent_id": pid,
                "pdf_page": 0,
                "book_page": "Tổng hợp",
                "chapter": "Công thức & Bảng chuẩn",
                "section": first_line,
                "context_header": header,
                "text": sec,
            }
            chunks.append(
                Chunk(
                    chunk_id=pid,
                    pdf_page=0,
                    book_page="Tổng hợp",
                    chapter="Công thức & Bảng chuẩn",
                    section=first_line,
                    text=sec,
                    context_header=header,
                    search_text=f"{header}\n{sec}",
                    parent_id=pid,
                )
            )

    return chunks, parents


def build_chunks_from_pages(
    pages: list[dict],
    max_chars: int = 850,
    overlap_chars: int = 180,
    curated_md_path: Path | None = None,
) -> list[Chunk]:
    chunks, _ = build_chunks_and_parents(pages, max_chars, overlap_chars, curated_md_path)
    return chunks


def save_chunks(chunks: list[Chunk], out_path: Path, parents: dict[str, dict] | None = None) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump([asdict(c) for c in chunks], f, ensure_ascii=False, indent=2)
    if parents is not None:
        parents_path = out_path.parent / "parents.json"
        with open(parents_path, "w", encoding="utf-8") as f:
            json.dump(parents, f, ensure_ascii=False, indent=2)


def load_chunks(path: Path) -> list[Chunk]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [Chunk(**item) for item in raw]


def load_parents(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
