
from pathlib import Path
from functools import lru_cache

import json
import re

from rank_bm25 import BM25Okapi

from src.retrieval import (
    retrieve,
    preprocess_query
)


BASE_PATH = Path(__file__).resolve().parent.parent

CHUNKS_PATH = (
    BASE_PATH / "data" / "processed"
    / "embedding_chunks.json"
)


def tokenize(text):
    """Convert text into lowercase keyword tokens."""

    return re.findall(r"\b\w+\b", text.lower())


def load_chunks():
    """Load the exact chunks stored in Qdrant."""

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        raise ValueError("No chunks found.")

    return chunks


@lru_cache(maxsize=1)
def build_bm25():
    """Build and cache the BM25 keyword index."""

    chunks = load_chunks()

    tokenized_corpus = [
        tokenize(chunk["text"])
        for chunk in chunks
    ]

    if not any(tokenized_corpus):
        raise ValueError("BM25 corpus contains no tokens.")

    bm25 = BM25Okapi(tokenized_corpus)

    print(f"BM25 index loaded: {len(chunks)} chunks")

    return bm25, chunks


def sparse_search(
    query,
    bm25,
    chunks,
    top_k=20,
    source=None
):
    """Retrieve passages using BM25 keyword relevance."""

    query = preprocess_query(query)

    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be positive.")

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    query_terms = set(query_tokens)

    scores = bm25.get_scores(query_tokens)

    # Keep chunks containing at least one query term.
    # Apply the source filter before selecting Top-K.
    candidate_indices = [
        index
        for index, chunk in enumerate(chunks)
        if (
            source is None
            or chunk["source"] == source
        )
        and query_terms.intersection(
            tokenize(chunk["text"])
        )
    ]

    ranked_indices = sorted(
        candidate_indices,
        key=lambda index: scores[index],
        reverse=True
    )[:top_k]

    results = []

    for rank, index in enumerate(ranked_indices, start=1):

        results.append({
            **chunks[index],
            "rank": rank,
            "bm25_score": float(scores[index])
        })

    return results


def reciprocal_rank_fusion(
    dense_results,
    sparse_results,
    k=60
):
    """Combine dense and sparse rankings using RRF."""

    if k <= 0:
        raise ValueError("RRF constant must be positive.")

    fused = {}

    rankings = [
        ("dense", dense_results),
        ("sparse", sparse_results)
    ]

    for method, results in rankings:

        seen = set()

        for rank, result in enumerate(results, start=1):

            chunk_id = result["chunk_id"]

            # Avoid duplicate contributions
            # from the same retrieval method.
            if chunk_id in seen:
                continue

            seen.add(chunk_id)

            if chunk_id not in fused:

                fused[chunk_id] = {
                    "chunk_id": chunk_id,
                    "source": result["source"],
                    "page": result["page"],
                    "text": result["text"],
                    "dense_rank": None,
                    "sparse_rank": None,
                    "dense_score": None,
                    "bm25_score": None,
                    "rrf_score": 0.0
                }

            fused[chunk_id]["rrf_score"] += (
                1 / (k + rank)
            )

            if method == "dense":

                fused[chunk_id]["dense_rank"] = rank

                fused[chunk_id]["dense_score"] = (
                    result["score"]
                )

            else:

                fused[chunk_id]["sparse_rank"] = rank

                fused[chunk_id]["bm25_score"] = (
                    result["bm25_score"]
                )

    ranked_results = sorted(
        fused.values(),
        key=lambda result: (
            -result["rrf_score"],
            result["chunk_id"]
        )
    )

    for rank, result in enumerate(
        ranked_results,
        start=1
    ):

        result["rank"] = rank

        # Maintain compatibility with build_context().
        result["score"] = result["rrf_score"]

    return ranked_results


def hybrid_retrieve(
    client,
    query,
    top_k=5,
    source=None,
    candidate_k=20,
    rrf_k=60
):
    """Execute the complete hybrid retrieval pipeline."""

    query = preprocess_query(query)

    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be positive.")

    if (
        type(candidate_k) is not int
        or candidate_k < top_k
    ):
        raise ValueError(
            "candidate_k must be at least top_k."
        )

    # Step 1: Dense semantic retrieval
    dense_results = retrieve(
        client=client,
        query=query,
        top_k=candidate_k,
        source=source
    )

    # Step 2: Build or reuse the BM25 index
    bm25, chunks = build_bm25()

    # Step 3: Sparse keyword retrieval
    sparse_results = sparse_search(
        query=query,
        bm25=bm25,
        chunks=chunks,
        top_k=candidate_k,
        source=source
    )

    # Step 4: Combine rankings
    fused_results = reciprocal_rank_fusion(
        dense_results=dense_results,
        sparse_results=sparse_results,
        k=rrf_k
    )

    # Step 5: Return final Top-K passages
    return fused_results[:top_k]
