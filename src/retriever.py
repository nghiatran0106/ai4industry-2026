"""
v2 Hybrid Offline Retriever with Parent-Child Context Expansion:
  1. Dual-View BM25 (accented + Vietnamese accent-folded tokens, preserving technical codes
     like 10BASE-T, RS-485, PROFIBUS-DP, AS-i, IPX/SPX, kbit/s)
  2. Dense Semantic Retrieval (BAAI/bge-m3, SHA-256 cache-validated numpy matrix on disk)
  3. Reciprocal Rank Fusion (RRF) across multi-query + option-aware queries
  4. Cross-Encoder Reranking (BAAI/bge-reranker-v2-m3)
  5. Parent-Child Expansion: expand top child matches to their full parent page/section so
     tables and multi-line formulas are never truncated before reaching the <=7B LLM.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk, load_chunks, load_parents, strip_accents
from .config import Settings, settings
from .query_expand import expand_technical_query

logger = logging.getLogger(__name__)

TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ỹ]+(?:[-./][0-9A-Za-zÀ-ỹ]+)*")

VI_STOPWORDS = {
    "là", "của", "và", "các", "có", "trong", "được", "cho", "với", "một", "những",
    "sau", "đây", "nào", "như", "thế", "về", "từ", "đến", "tại", "bằng", "theo",
    "hay", "hoặc", "khi", "thì", "mà", "để", "này", "đó", "nhiều", "bao", "nhiêu",
    "câu", "chọn", "đáp", "án", "đúng", "sai",
    "la", "cua", "va", "cac", "co", "duoc", "voi", "mot", "nhung", "day", "nao",
    "nhu", "the", "ve", "tu", "den", "tai", "bang", "hoac", "thi", "ma", "de",
    "nay", "do", "nhieu", "cau", "chon", "dap", "an", "dung",
}


def tokenize_tech_vi(text: str, fold_accents: bool = False) -> list[str]:
    """Tokenize Vietnamese + technical terms; also emit sub-parts of hyphenated/slashed tokens."""
    s = strip_accents(text) if fold_accents else text
    s = s.lower()
    raw_tokens = TOKEN_RE.findall(s)
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in VI_STOPWORDS or len(tok) == 0:
            continue
        tokens.append(tok)
        if any(sep in tok for sep in ("-", "/", ".")):
            for sub in re.split(r"[-/.]", tok):
                if len(sub) >= 2 and sub not in VI_STOPWORDS:
                    tokens.append(sub)
    return tokens


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None
    parent_text: str = ""


def _resolve_device(pref: str) -> str:
    if pref != "auto":
        return pref
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class HybridRetriever:
    """Offline Hybrid Retriever combining Dual-BM25, BGE-M3 Dense, RRF, BGE-Reranker-v2-M3, and Parent-Child."""

    def __init__(self, cfg: Settings = settings):
        self.cfg = cfg
        self.chunks: list[Chunk] = []
        self.parents: dict[str, dict] = {}
        self.bm25_exact: BM25Okapi | None = None
        self.bm25_folded: BM25Okapi | None = None

        self.embed_model = None
        self.embeddings: np.ndarray | None = None
        self.reranker = None
        self.device = _resolve_device(cfg.device)
        self.dense_ready = False
        self.reranker_ready = False

    def load(self) -> None:
        if not self.cfg.chunks_path.exists():
            raise FileNotFoundError(
                f"Chunks file not found at {self.cfg.chunks_path}. Run scripts/02_build_index.py first."
            )
        self.chunks = load_chunks(self.cfg.chunks_path)
        self.parents = load_parents(self.cfg.parents_path)
        logger.info(
            "Loaded %d child chunks and %d parent pages from %s",
            len(self.chunks),
            len(self.parents),
            self.cfg.chunks_path.parent,
        )

        # 1. Dual-view BM25
        exact_corpus = [tokenize_tech_vi(c.search_text, fold_accents=False) for c in self.chunks]
        folded_corpus = [tokenize_tech_vi(c.search_text, fold_accents=True) for c in self.chunks]
        self.bm25_exact = BM25Okapi(exact_corpus)
        self.bm25_folded = BM25Okapi(folded_corpus)
        logger.info("Dual-view BM25 index ready.")

        # 2. Dense embeddings (BAAI/bge-m3) with SHA-256 auto-invalidation
        if self.cfg.enable_dense:
            try:
                from sentence_transformers import SentenceTransformer
                import torch

                logger.info("Loading embedding model %s on %s...", self.cfg.embed_model, self.device)
                st_kwargs = {"model_kwargs": {"torch_dtype": torch.float16}} if self.device == "cuda" else {}
                self.embed_model = SentenceTransformer(self.cfg.embed_model, device=self.device, **st_kwargs)
                chunks_hash = hashlib.sha256(self.cfg.chunks_path.read_bytes()).hexdigest()[:16]
                hash_file = self.cfg.embeddings_path.with_suffix(".sha256")
                if (
                    self.cfg.embeddings_path.exists()
                    and hash_file.exists()
                    and hash_file.read_text().strip() == chunks_hash
                ):
                    arr = np.load(self.cfg.embeddings_path)
                    if arr.shape[0] == len(self.chunks):
                        self.embeddings = arr.astype(np.float32)
                        logger.info("Loaded cached dense embeddings %s (hash=%s)", self.embeddings.shape, chunks_hash)
                if self.embeddings is None:
                    logger.info("Computing dense embeddings for %d chunks...", len(self.chunks))
                    texts = [c.search_text for c in self.chunks]
                    self.embeddings = self.embed_model.encode(
                        texts,
                        batch_size=32,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                        convert_to_numpy=True,
                    ).astype(np.float32)
                    self.cfg.embeddings_path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(self.cfg.embeddings_path, self.embeddings)
                    hash_file.write_text(chunks_hash)
                    logger.info("Saved dense embeddings to %s (hash=%s)", self.cfg.embeddings_path, chunks_hash)
                self.dense_ready = True
            except Exception as e:
                logger.warning("Dense retrieval unavailable (%s). Falling back to Dual-BM25.", e)
                self.dense_ready = False

        # 3. Cross-Encoder Reranker (BAAI/bge-reranker-v2-m3)
        if self.cfg.enable_reranker:
            try:
                from sentence_transformers import CrossEncoder
                import torch

                logger.info("Loading reranker %s on %s...", self.cfg.rerank_model, self.device)
                ce_kwargs = {"automodel_args": {"torch_dtype": torch.float16}} if self.device == "cuda" else {}
                try:
                    self.reranker = CrossEncoder(self.cfg.rerank_model, device=self.device, max_length=512, **ce_kwargs)
                except TypeError:
                    self.reranker = CrossEncoder(self.cfg.rerank_model, device=self.device, max_length=512)
                self.reranker_ready = True
                logger.info("Cross-Encoder reranker ready.")
            except Exception as e:
                logger.warning("Reranker unavailable (%s). Using RRF ranking directly.", e)
                self.reranker_ready = False

    def _attach_parent(self, rc: RetrievedChunk) -> RetrievedChunk:
        if rc.chunk.parent_id and rc.chunk.parent_id in self.parents:
            rc.parent_text = self.parents[rc.chunk.parent_id].get("text", "")
        return rc

    def _bm25_rank_list(self, query: str, top_k: int) -> list[int]:
        assert self.bm25_exact is not None and self.bm25_folded is not None
        q_exact = tokenize_tech_vi(query, fold_accents=False)
        q_folded = tokenize_tech_vi(query, fold_accents=True)
        if not q_folded:
            return []
        s_exact = self.bm25_exact.get_scores(q_exact) if q_exact else np.zeros(len(self.chunks))
        s_folded = self.bm25_folded.get_scores(q_folded)
        max_e = float(np.max(s_exact)) or 1.0
        max_f = float(np.max(s_folded)) or 1.0
        combined = 0.55 * (s_exact / max_e) + 0.45 * (s_folded / max_f)
        top_idx = np.argsort(combined)[::-1][:top_k]
        return [int(i) for i in top_idx if combined[i] > 0]

    def _dense_rank_list(self, query: str, top_k: int) -> list[int]:
        if not self.dense_ready or self.embed_model is None or self.embeddings is None:
            return []
        q_vec = self.embed_model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
        )[0].astype(np.float32)
        scores = self.embeddings @ q_vec
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [int(i) for i in top_idx]

    def retrieve(
        self,
        query: str,
        extra_queries: Iterable[str] = (),
        top_k: int | None = None,
        use_reranker: bool = True,
    ) -> list[RetrievedChunk]:
        """Multi-query Hybrid RRF + Cross-Encoder Reranking with Parent attachment."""
        k_final = top_k or self.cfg.final_top_k
        rrf_k = self.cfg.rrf_k

        all_queries = [query] + [q for q in extra_queries if q and q.strip()]
        rrf_scores: dict[int, float] = {}
        bm25_best_rank: dict[int, int] = {}
        dense_best_rank: dict[int, int] = {}

        for qi, q in enumerate(all_queries):
            weight = 1.0 if qi == 0 else 0.55

            bm_ids = self._bm25_rank_list(q, self.cfg.bm25_top_k)
            for rank, idx in enumerate(bm_ids, start=1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + weight * (1.0 / (rrf_k + rank))
                if idx not in bm25_best_rank or rank < bm25_best_rank[idx]:
                    bm25_best_rank[idx] = rank

            if self.dense_ready:
                dn_ids = self._dense_rank_list(q, self.cfg.dense_top_k)
                for rank, idx in enumerate(dn_ids, start=1):
                    rrf_scores[idx] = rrf_scores.get(idx, 0.0) + weight * (1.15 / (rrf_k + rank))
                    if idx not in dense_best_rank or rank < dense_best_rank[idx]:
                        dense_best_rank[idx] = rank

        if not rrf_scores:
            return []

        candidate_ids = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[
            : self.cfg.rerank_candidates
        ]

        if use_reranker and self.reranker_ready and self.reranker is not None and len(candidate_ids) > 1:
            pairs = [(query, self.chunks[idx].search_text) for idx in candidate_ids]
            ce_scores = self.reranker.predict(pairs, batch_size=32, show_progress_bar=False)
            scored = [
                self._attach_parent(
                    RetrievedChunk(
                        chunk=self.chunks[idx],
                        score=float(ce_s),
                        bm25_rank=bm25_best_rank.get(idx),
                        dense_rank=dense_best_rank.get(idx),
                        rerank_score=float(ce_s),
                    )
                )
                for idx, ce_s in zip(candidate_ids, ce_scores)
            ]
            scored.sort(key=lambda r: r.score, reverse=True)
            return scored[:k_final]

        return [
            self._attach_parent(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    score=rrf_scores[idx],
                    bm25_rank=bm25_best_rank.get(idx),
                    dense_rank=dense_best_rank.get(idx),
                )
            )
            for idx in candidate_ids[:k_final]
        ]

    @staticmethod
    def _split_compound_entities(opt_text: str) -> list[str]:
        """Extract individual technical entities from comma/semicolon-separated option lists (e.g. 'AS-i, CAN, ControlNet')."""
        s = opt_text.strip()
        if len(s) > 120:
            return []
        parts = [p.strip(" .;:()") for p in re.split(r"[,;/]|\bvà\b", s, flags=re.IGNORECASE) if p.strip(" .;:()")]
        if len(parts) < 2 or len(parts) > 6:
            return []
        return [p for p in parts if 2 <= len(p) <= 35]

    def retrieve_for_mcq(
        self,
        question: str,
        options: dict[str, str],
        question_type: str = "single",
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """
        v6 Entity- & Option-Aware Retrieval tailored for technical MCQ:
          - Runs Hybrid Dual-BM25 + Dense + Cross-Encoder Rerank on question + options.
          - For Multi-Choice (and compound-list options): runs sub-2ms per-option + per-entity
            BM25 micro-retrieval so EVERY protocol/method listed across A/B/C/D has direct textbook proof!
        """
        opt_items = [(k, v.strip()) for k, v in sorted(options.items()) if v and v.strip()]
        meaningful_opts = [
            (k, v)
            for k, v in opt_items
            if strip_accents(v).lower() not in {"dung", "sai", "true", "false"}
        ]

        primary = question if not meaningful_opts else f"{question}\n" + " ; ".join(v for _, v in meaningful_opts)
        extras: list[str] = [question]
        expanded = expand_technical_query(primary)
        if expanded:
            extras.append(expanded)
        for _, opt_text in meaningful_opts:
            extras.append(f"{question[:180]} {opt_text}")

        k_target = top_k or self.cfg.final_top_k
        base_hits = self.retrieve(primary, extra_queries=extras, top_k=k_target)

        if question_type != "multi" or not meaningful_opts:
            return base_hits

        # Multi-Choice: guarantee direct evidence for EVERY option AND EVERY sub-entity (fast RRF + BM25)
        merged = list(base_hits[: max(4, k_target - 1)])
        seen_ids = {h.chunk.chunk_id for h in merged}
        seen_pages_ent: dict[int, int] = {}

        # 1. Per-option RRF coverage
        for _, opt_text in meaningful_opts:
            opt_expanded = expand_technical_query(opt_text)
            extra_opt = [opt_expanded] if opt_expanded else []
            opt_hits = self.retrieve(opt_text, extra_queries=extra_opt, top_k=2, use_reranker=False)
            added = 0
            for oh in opt_hits:
                if oh.chunk.chunk_id not in seen_ids:
                    seen_ids.add(oh.chunk.chunk_id)
                    merged.append(oh)
                    added += 1
                    if added >= 2:
                        break

        # 2. Sub-2ms per-entity BM25 micro-retrieval for compound protocol/method lists
        all_entities: list[str] = []
        for _, opt_text in meaningful_opts:
            all_entities.extend(self._split_compound_entities(opt_text))
        for ent in list(dict.fromkeys(all_entities))[:8]:
            ent_q = f"{ent} {expand_technical_query(ent)}".strip()
            for idx in self._bm25_rank_list(ent_q, 2):
                ch = self.chunks[idx]
                if ch.chunk_id not in seen_ids and seen_pages_ent.get(ch.pdf_page, 0) < 2:
                    seen_ids.add(ch.chunk_id)
                    seen_pages_ent[ch.pdf_page] = seen_pages_ent.get(ch.pdf_page, 0) + 1
                    merged.append(self._attach_parent(RetrievedChunk(chunk=ch, score=0.01, bm25_rank=1)))
                    break

        return merged[: k_target + 6]
