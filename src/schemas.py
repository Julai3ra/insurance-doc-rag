from typing import List, Literal, Optional, Set
from pydantic import BaseModel, Field


class Citation(BaseModel):
    chunk_id: str = Field(..., description="Exact chunk_id from retrieved context")
    doc_id: str
    page: int
    section_or_clause: str
    quote: Optional[str] = Field(None, description="Short verbatim supporting span")


class Claim(BaseModel):
    statement: str = Field(..., description="Atomic factual claim answering the question")
    chunk_ids: List[str] = Field(
        ...,
        min_length=1,
        description="One or more retrieved chunk_ids supporting this claim",
    )


class RAGResponse(BaseModel):
    query: str
    status: Literal["answered", "insufficient_evidence"]
    answer: str
    claims: List[Claim] = Field(default_factory=list)
    citations: List[Citation] = Field(default_factory=list)
    effective_date_filter: Optional[str] = None
    notes: Optional[str] = None

    def validate_citations_against(self, retrieved_chunk_ids: Set[str]) -> List[str]:
        """Post-check (R-06): returns any invalid/unretrieved chunk_ids."""
        invalid_ids: Set[str] = set()
        for claim in self.claims:
            for cid in claim.chunk_ids:
                if cid not in retrieved_chunk_ids:
                    invalid_ids.add(cid)
        for cit in self.citations:
            if cit.chunk_id not in retrieved_chunk_ids:
                invalid_ids.add(cit.chunk_id)
        return sorted(invalid_ids)