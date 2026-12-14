
from src.embeddings import embed_query
from src.vector_store import search_vectors


def preprocess_query(query):
    """Clean and validate the user's research question."""

    if not isinstance(query, str):
        raise TypeError("Query must be a string.")

    query = " ".join(query.split())

    if not query:
        raise ValueError("Query cannot be empty.")

    return query


def retrieve(client, query, top_k=5, source=None):
    """Retrieve relevant passages from Qdrant."""

    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    # Step 1: Preprocess the query
    query = preprocess_query(query)

    # Step 2: Generate query embedding
    query_vector = embed_query(query)

    # Step 3: Retrieve relevant passages
    results = search_vectors(
        client=client,
        query_vector=query_vector,
        top_k=top_k,
        source=source
    )

    # Step 4: Format retrieval results
    formatted_results = []

    for rank, result in enumerate(results, start=1):

        formatted_results.append({
            "rank": rank,
            "chunk_id": result["chunk_id"],
            "source": result["source"],
            "page": result["page"],
            "text": result["text"],
            "score": float(result["score"])
        })

    return formatted_results


def build_context(results):
    """Construct LLM context and traceable source citations."""

    context_blocks = []
    citations = {}

    for index, result in enumerate(results, start=1):

        citation_id = f"S{index}"

        block = (
            f"[{citation_id}]\n"
            f"Source: {result['source']}\n"
            f"Page: {result['page']}\n"
            f"Content: {result['text']}"
        )

        context_blocks.append(block)

        citations[citation_id] = {
            "source": result["source"],
            "page": result["page"],
            "chunk_id": result["chunk_id"],
            "score": result["score"]
        }

    context = "\n\n---\n\n".join(context_blocks)

    return context, citations
