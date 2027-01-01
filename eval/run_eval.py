import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.pipeline import GroundedRAGPipeline
from src.retriever import HybridRetriever


def load_cases(path: Path) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M3 RAG evaluation harness.")
    parser.add_argument("--dataset", default="eval/test_cases.jsonl")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--out", default="eval/eval_report.json")
    args = parser.parse_args()

    retriever = HybridRetriever.from_jsonl_dir(args.processed_dir)
    pipeline = GroundedRAGPipeline(retriever, min_dense_score=0.25, min_bm25_score=0.5)
    cases = load_cases(Path(args.dataset))

    recalls: List[float] = []
    cit_precisions: List[float] = []
    faithfulness_scores: List[float] = []
    abstention_hits: List[float] = []
    latencies_ms: List[float] = []
    rows: List[Dict[str, Any]] = []

    for case in cases:
        query = case["query"]
        expected_status = case["expected_status"]
        expected_ids = set(case.get("expected_chunk_ids", []))
        must_include = case.get("must_include", [])

        t0 = time.perf_counter()
        retrieved = retriever.retrieve(
            query=query,
            top_k=args.top_k,
            doc_id_filter=case.get("doc_id_filter"),
            latest_only=bool(case.get("latest_only", False)),
        )
        response = pipeline.answer(
            query=query,
            top_k=args.top_k,
            doc_id_filter=case.get("doc_id_filter"),
            latest_only=bool(case.get("latest_only", False)),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        retrieved_ids = {r.chunk.chunk_id for r in retrieved}
        cited_ids = {c.chunk_id for c in response.citations}

        # Recall@k (only when expected_ids are defined)
        if expected_ids:
            recalls.append(len(expected_ids & retrieved_ids) / len(expected_ids))

        # Citation precision (valid retrieved IDs among cited IDs)
        if response.status == "answered":
            if cited_ids:
                cit_precisions.append(len(cited_ids & retrieved_ids) / len(cited_ids))
            else:
                cit_precisions.append(0.0)

            # Faithfulness proxy: required substrings present in grounded answer
            if must_include:
                hit = all(tok.lower() in response.answer.lower() for tok in must_include)
                faithfulness_scores.append(1.0 if hit else 0.0)
        else:
            # Abstention should emit zero citations
            cit_precisions.append(1.0 if len(cited_ids) == 0 else 0.0)

        abstention_hits.append(1.0 if response.status == expected_status else 0.0)

        rows.append(
            {
                "id": case["id"],
                "category": case["category"],
                "status": response.status,
                "expected_status": expected_status,
                "retrieved_ids": sorted(retrieved_ids),
                "cited_ids": sorted(cited_ids),
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    summary = {
        "total_cases": len(cases),
        "top_k": args.top_k,
        "recall_at_k": round(float(np.mean(recalls)), 4) if recalls else 0.0,
        "citation_precision": round(float(np.mean(cit_precisions)), 4) if cit_precisions else 0.0,
        "faithfulness": round(float(np.mean(faithfulness_scores)), 4) if faithfulness_scores else 0.0,
        "abstention_accuracy": round(float(np.mean(abstention_hits)), 4) if abstention_hits else 0.0,
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0,
    }

    report = {"summary": summary, "results": rows}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== M3 Evaluation Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"Saved detailed report -> {out_path}")


if __name__ == "__main__":
    main()