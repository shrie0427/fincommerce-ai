
from functools import lru_cache

import numpy as np

from sentence_transformers import CrossEncoder

from src.retrieval import preprocess_query
from src.hybrid_retrieval import hybrid_retrieve


RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L6-v2"
)


@lru_cache(maxsize=1)
def load_reranker():
    """Load the cross-encoder once per process."""

    print(f"\nLoading reranker: {RERANKER_MODEL}")

    model = CrossEncoder(
        RERANKER_MODEL,
        max_length=512,
        device="cpu"
    )

    print("Cross-encoder loaded successfully!")

    return model


def rerank(query, documents, top_k=5):
    """Rerank retrieved passages using a cross-encoder."""

    query = preprocess_query(query)

    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be positive.")

    if not documents:
        return []

    model = load_reranker()

    # Construct question-passage pairs
    pairs = [
        (query, document["text"])
        for document in documents
    ]

    # Generate relevance scores
    scores = model.predict(
        pairs,
        batch_size=8,
        show_progress_bar=False,
        convert_to_numpy=True
    )

    scores = np.asarray(scores).reshape(-1)

    if len(scores) != len(documents):
        raise ValueError("Reranker score count mismatch.")

    if not np.isfinite(scores).all():
        raise ValueError("Invalid reranker scores.")

    ranked_documents = []

    for document, score in zip(documents, scores):

        ranked_documents.append({
            **document,
            "previous_rank": document["rank"],
            "reranker_score": float(score)
        })

    # Sort from highest to lowest relevance
    ranked_documents.sort(
        key=lambda document: (
            -document["reranker_score"],
            document["previous_rank"]
        )
    )

    final_results = ranked_documents[:top_k]

    # Assign new ranking positions
    for rank, document in enumerate(
        final_results,
        start=1
    ):

        document["rank"] = rank

        # Maintain compatibility with build_context()
        document["score"] = document["reranker_score"]

    return final_results


def advanced_retrieve(
    client,
    query,
    top_k=5,
    source=None,
    candidate_k=20,
    rerank_k=10
):
    """Hybrid retrieval followed by cross-encoder reranking."""

    query = preprocess_query(query)

    if not 0 < top_k <= rerank_k <= candidate_k:
        raise ValueError(
            "Expected 0 < top_k <= rerank_k <= candidate_k."
        )

    # Stage 1: Dense + BM25 + RRF
    candidates = hybrid_retrieve(
        client=client,
        query=query,
        top_k=rerank_k,
        source=source,
        candidate_k=candidate_k,
        rrf_k=60
    )

    # Stage 2: Cross-encoder reranking
    results = rerank(
        query=query,
        documents=candidates,
        top_k=top_k
    )

    return results
