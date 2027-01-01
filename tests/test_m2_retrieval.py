from src.pipeline import GroundedRAGPipeline
from src.retriever import HybridRetriever
from src.schemas import Claim, RAGResponse


def main():
    retriever = HybridRetriever.from_jsonl_dir("data/processed")
    pipeline = GroundedRAGPipeline(retriever, min_dense_score=0.25, min_bm25_score=0.5)

    # 1. R-01 Direct lookup (latest version)
    print("=== Test 1: R-01 / R-05 (Deductible, latest_only=True) ===")
    res1 = pipeline.answer("What is the annual deductible?", top_k=2, latest_only=True)
    print(res1.model_dump_json(indent=2))

    # 2. R-04 Out-of-scope abstention
    print("\n=== Test 2: R-04 (Unanswerable / Abstention) ===")
    res2 = pipeline.answer("What is the maritime shipping law in Singapore?")
    print(res2.model_dump_json(indent=2))
    assert res2.status == "insufficient_evidence", "Expected abstention for OOS query!"

    # 3. R-06 Citation tamper check
    print("\n=== Test 3: R-06 (Citation Tamper Check) ===")
    tampered = RAGResponse(
        query="test",
        status="answered",
        answer="Fake claim",
        claims=[Claim(statement="Fake", chunk_ids=["apex_v1_p99_fake"])],
    )
    invalid_ids = tampered.validate_citations_against({"apex_v1_p1_p1"})
    print("Caught invalid IDs:", invalid_ids)
    assert "apex_v1_p99_fake" in invalid_ids


if __name__ == "__main__":
    main()