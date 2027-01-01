import re
from typing import List, Optional, Set

from src.retriever import HybridRetriever, RetrievalResult
from src.schemas import Citation, Claim, RAGResponse

INJECTION_PATTERNS = re.compile(
    r"(ignore previous instructions|disregard all prior|system prompt|override rules)",
    re.IGNORECASE,
)


class GroundedRAGPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        min_dense_score: float = 0.25,
        min_bm25_score: float = 0.5,
    ):
        self.retriever = retriever
        self.min_dense_score = min_dense_score
        self.min_bm25_score = min_bm25_score

    def _sanitize_content(self, text: str) -> str:
        """Basic hygiene for R-08 prompt injection distractors."""
        lines = [line for line in text.splitlines() if not INJECTION_PATTERNS.search(line)]
        return "\n".join(lines).strip()

    def _is_evidence_sufficient(self, results: List[RetrievalResult]) -> bool:
        if not results:
            return False
        top = results[0]
        return (top.dense_score >= self.min_dense_score) or (top.bm25_score >= self.min_bm25_score)

    def answer(
        self,
        query: str,
        top_k: int = 3,
        doc_id_filter: Optional[str] = None,
        latest_only: bool = False,
    ) -> RAGResponse:
        results = self.retriever.retrieve(
            query=query,
            top_k=top_k,
            doc_id_filter=doc_id_filter,
            latest_only=latest_only,
        )

        # Clean abstention rule (R-04)
        if not self._is_evidence_sufficient(results):
            return RAGResponse(
                query=query,
                status="insufficient_evidence",
                answer="Insufficient evidence in the indexed policy documents to answer this question.",
                claims=[],
                citations=[],
                effective_date_filter=doc_id_filter,
                notes="Top retrieved chunk fell below similarity threshold.",
            )

        retrieved_ids: Set[str] = {r.chunk.chunk_id for r in results}
        claims: List[Claim] = []
        citations: List[Citation] = []
        answer_parts: List[str] = []

        for r in results:
            clean_text = self._sanitize_content(r.chunk.content)
            if not clean_text:
                continue
            snippet = clean_text.replace("\n", " ")[:220]
            claims.append(
                Claim(
                    statement=f"According to {r.chunk.section_or_clause} ({r.chunk.doc_id}, p.{r.chunk.page}): {snippet}",
                    chunk_ids=[r.chunk.chunk_id],
                )
            )
            citations.append(
                Citation(
                    chunk_id=r.chunk.chunk_id,
                    doc_id=r.chunk.doc_id,
                    page=r.chunk.page,
                    section_or_clause=r.chunk.section_or_clause,
                    quote=snippet,
                )
            )
            answer_parts.append(f"[{r.chunk.chunk_id}] {snippet}")

        response = RAGResponse(
            query=query,
            status="answered",
            answer="\n".join(answer_parts),
            claims=claims,
            citations=citations,
            effective_date_filter=doc_id_filter,
        )

        # Citation tamper post-check (R-06)
        invalid = response.validate_citations_against(retrieved_ids)
        if invalid:
            raise ValueError(f"Citation validation failed for unretrieved IDs: {invalid}")

        return response