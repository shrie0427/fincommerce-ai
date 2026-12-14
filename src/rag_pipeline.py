
import time

from src.reranker import advanced_retrieve
from src.reranker import advanced_retrieve
from src.retrieval import (
    preprocess_query,
    retrieve,
    build_context
)

from src.generation import (
    generate_answer,
    validate_citations,
    INSUFFICIENT_EVIDENCE
)


def rag_pipeline(
    client,
    question,
    top_k=5,
    source=None,
    retriever= advanced_retrieve
):
    """Execute the complete baseline RAG pipeline."""

    start_time = time.perf_counter()

    question = preprocess_query(question)

    # Stage 1: Retrieve relevant research passages
    retrieval_start = time.perf_counter()

    results = retriever(
    client=client,
    query=question,
    top_k=top_k,
    source=source
)

    # Stage 2: Construct context and citations
    context, citations = build_context(results)

    retrieval_time = (
        time.perf_counter() - retrieval_start
    )

    # Stage 3: Generate an answer
    generation_start = time.perf_counter()

    if not results:

        answer = INSUFFICIENT_EVIDENCE
        status = "insufficient_evidence"
        cited_sources = []

    else:

        raw_answer = generate_answer(
            question,
            context
        )

        # Stage 4: Validate citations
        valid, cited_ids = validate_citations(
            raw_answer,
            citations
        )

        if raw_answer == "INSUFFICIENT_EVIDENCE":

            answer = INSUFFICIENT_EVIDENCE
            status = "insufficient_evidence"
            cited_sources = []

        elif not valid:

            answer = (
                "The generated answer could not pass "
                "citation validation."
            )

            status = "citation_validation_failed"
            cited_sources = []

        else:

            answer = raw_answer
            status = "answered"

            cited_sources = [
                {
                    "citation_id": citation_id,
                    **citations[citation_id]
                }
                for citation_id in cited_ids
            ]

    generation_time = (
        time.perf_counter() - generation_start
    )

    total_time = time.perf_counter() - start_time

    # Stage 5: Return structured output
    return {
        "question": question,
        "answer": answer,
        "status": status,
        "sources": cited_sources,
        "retrieved_chunks": results,
        "metrics": {
            "retrieved_count": len(results),
            "citation_count": len(cited_sources),
            "retrieval_time_ms": round(
                retrieval_time * 1000, 2
            ),
            "generation_time_ms": round(
                generation_time * 1000, 2
            ),
            "total_time_ms": round(
                total_time * 1000, 2
            )
        }
    }
