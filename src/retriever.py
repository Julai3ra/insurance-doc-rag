import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.models import DocumentChunk


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9\.\-\/₹]+", text.lower())


@dataclass
class RetrievalResult:
    chunk: DocumentChunk
    rrf_score: float
    dense_score: float
    bm25_score: float


class HybridRetriever:
    def __init__(
        self,
        chunks: List[DocumentChunk],
        embedding_model: str = "all-MiniLM-L6-v2",
        rrf_k: int = 60,
    ):
        if not chunks:
            raise ValueError("Cannot initialize HybridRetriever with empty chunks list.")
        self.chunks = chunks
        self.rrf_k = rrf_k
        self.chunk_by_id: Dict[str, DocumentChunk] = {c.chunk_id: c for c in chunks}

        # 1. BM25 index (exact keywords, clause numbers, ₹ figures)
        self.tokenized_corpus = [_tokenize(f"{c.section_or_clause} {c.content}") for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        # 2. Dense FAISS index (semantic meaning)
        self.encoder = SentenceTransformer(embedding_model)
        texts = [f"{c.section_or_clause}\n{c.content}" for c in chunks]
        embeddings = self.encoder.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        self.embeddings = embeddings.astype(np.float32)

        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # Inner product on normalized vectors = cosine similarity
        self.index.add(self.embeddings)

    @classmethod
    def from_jsonl_dir(
        cls,
        processed_dir: str = "data/processed",
        embedding_model: str = "all-MiniLM-L6-v2",
    ) -> "HybridRetriever":
        chunks: List[DocumentChunk] = []
        for path in sorted(Path(processed_dir).glob("*.jsonl")):
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    data = json.loads(line)
                    chunks.append(DocumentChunk(**data))
        return cls(chunks=chunks, embedding_model=embedding_model)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        doc_id_filter: Optional[str] = None,
        latest_only: bool = False,
    ) -> List[RetrievalResult]:
        # Candidate pool (filter by doc_id if requested)
        allowed_indices = [
            i for i, c in enumerate(self.chunks)
            if (doc_id_filter is None or c.doc_id == doc_id_filter)
        ]
        if not allowed_indices:
            return []

        if latest_only:
            dates = [self.chunks[i].effective_date for i in allowed_indices if self.chunks[i].effective_date]
            if dates:
                max_date = max(dates)
                allowed_indices = [
                    i for i in allowed_indices if self.chunks[i].effective_date == max_date
                ]

        # BM25 scores
        q_tokens = _tokenize(query)
        bm25_all = self.bm25.get_scores(q_tokens)

        # Dense cosine similarity scores
        q_emb = self.encoder.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
        dense_scores_raw, dense_ids_raw = self.index.search(q_emb, len(self.chunks))
        dense_map: Dict[int, float] = {
            int(idx): float(score) for idx, score in zip(dense_ids_raw[0], dense_scores_raw[0])
        }

        # Rank allowed candidates by dense & BM25
        dense_ranked = sorted(allowed_indices, key=lambda i: dense_map.get(i, 0.0), reverse=True)
        bm25_ranked = sorted(allowed_indices, key=lambda i: float(bm25_all[i]), reverse=True)

        dense_rank_pos = {idx: rank for rank, idx in enumerate(dense_ranked, start=1)}
        bm25_rank_pos = {idx: rank for rank, idx in enumerate(bm25_ranked, start=1)}

        results: List[RetrievalResult] = []
        for idx in allowed_indices:
            rrf = (1.0 / (self.rrf_k + dense_rank_pos[idx])) + (1.0 / (self.rrf_k + bm25_rank_pos[idx]))
            results.append(
                RetrievalResult(
                    chunk=self.chunks[idx],
                    rrf_score=rrf,
                    dense_score=dense_map.get(idx, 0.0),
                    bm25_score=float(bm25_all[idx]),
                )
            )

        results.sort(key=lambda r: r.rrf_score, reverse=True)
        return results[:top_k]