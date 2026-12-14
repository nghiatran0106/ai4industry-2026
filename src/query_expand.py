"""
Domain-specific bilingual (Vietnamese <-> English) industrial networking query expansion.
Helps bridge paraphrased exam questions with textbook phrasing (Hoang Minh Son, 2006)
without any external API calls (100% offline).
"""

from __future__ import annotations

import re
from .chunking import strip_accents

# Curated bilingual synonym groups strictly from industrial networking domain
SYNONYM_GROUPS: list[tuple[str, ...]] = (
    ("cap xoan cap", "doi day xoan", "twisted pair", "stp", "utp"),
    ("cap dong truc", "coaxial", "10base2", "10base5"),
    ("cap quang", "soi quang", "soi thuy tinh", "optical fiber", "smf", "mmf"),
    ("hinh sao", "star topology", "cau truc sao"),
    ("hinh vong", "ring topology", "mach vong", "token ring"),
    ("ban song cong", "hai chieu gian doan", "half-duplex", "half duplex"),
    ("song cong", "hai chieu dong thoi", "full-duplex", "full duplex"),
    ("don cong", "mot chieu", "simplex"),
    ("dai co so", "baseband", "truyen tai dai co so"),
    ("dai rong", "bang rong", "broadband", "truyen tai dai rong"),
    ("dai mang", "carrierband", "truyen tai dai mang"),
    ("nhoi bit", "bit stuffing", "chen bit"),
    ("bit chan le", "parity bit", "kiem tra chan le", "1d parity", "2d parity"),
    ("khoang cach hamming", "hamming distance", "hamming"),
    ("chu ky bit", "thoi gian bit", "tb = 1/v", "bit period"),
    ("thoi gian lan truyen", "propagation delay", "hang so dien moi", "he so giam toc"),
    ("toc do baud", "toc do nhip", "baud rate", "toc do truyen bit"),
    ("ma hoa manchester", "manchester", "manchester ii"),
    ("ma hoa nrz", "nrz", "non-return to zero"),
    ("apm", "dieu che xung xoay chieu", "alternating pulse modulation"),
    ("truy nhap bus", "medium access", "mac", "csma/cd", "csma/ca", "token passing", "master/slave", "tdma"),
    ("bus truong", "fieldbus", "cap truong", "bus cam bien", "bus chap hanh"),
    ("bus he thong", "system bus", "phan cap chuc nang", "mang cong ty", "mang xi nghiep"),
    ("sds", "smart distributed system", "canopen", "devicenet", "can"),
    ("controlnet", "foundation fieldbus", "interbus", "profibus", "as-i", "modbus"),
    ("lop vat ly", "physical layer", "lop 1"),
    ("lop lien ket du lieu", "data link layer", "lop 2", "fdl"),
    ("lop mang", "network layer", "lop 3"),
    ("lop van chuyen", "transport layer", "lop 4"),
    ("lop ung dung", "application layer", "lop 7"),
    ("bit troi", "dominant bit", "bit lan", "recessive bit"),
    ("bo lap", "repeater", "cau noi", "bridge", "bo dinh tuyen", "router", "cong giao tiep", "gateway"),
)


def expand_technical_query(query: str) -> str:
    """Append compact domain synonyms matched in the query to boost Hybrid BM25 + Dense recall."""
    folded = strip_accents(query).lower()
    additions: list[str] = []
    for group in SYNONYM_GROUPS:
        if any(term in folded for term in group):
            for term in group:
                if term not in folded and term not in additions:
                    additions.append(term)
            if len(additions) >= 8:
                break
    if not additions:
        return ""
    return query[:200] + " " + " ".join(additions[:8])
