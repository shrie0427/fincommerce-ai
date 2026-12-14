
import time

from src.embeddings import embed_query

from src.vector_store import (
    COLLECTION_NAME,
    get_client,
    search_vectors,
    get_collection_stats
)


def main():

    print("=" * 60)
    print("FINCOMMERCE AI - QDRANT SEMANTIC SEARCH")
    print("=" * 60)

    client = get_client()

    try:

        if not client.collection_exists(COLLECTION_NAME):
            print("Run build_vector_db.py first.")
            return

        stats = get_collection_stats(client)

        print(f"\nCollection: {stats['collection_name']}")
        print(f"Stored vectors: {stats['total_points']}")
        print(f"Dimensions: {stats['vector_size']}")

        while True:

            query = input(
                "\nEnter your research question: "
            ).strip()

            if query.lower() in ["exit", "quit"]:
                print("Search completed.")
                break

            if not query:
                continue

            start_time = time.perf_counter()

            # Convert query into a vector
            query_vector = embed_query(query)

            embedding_time = time.perf_counter() - start_time

            # Retrieve relevant research passages
            retrieval_start = time.perf_counter()

            results = search_vectors(
                client,
                query_vector,
                top_k=5
            )

            retrieval_time = (
                time.perf_counter() - retrieval_start
            )

            print("\nTOP 5 RELEVANT RESEARCH PASSAGES")
            print("=" * 60)

            for rank, result in enumerate(results, start=1):

                print(f"\nRank: {rank}")
                print(f"Similarity: {result['score']:.4f}")
                print(f"Source: {result['source']}")
                print(f"Page: {result['page']}")
                print(f"Chunk ID: {result['chunk_id']}")

                print("\nRetrieved text:")
                print(result["text"][:500])

                print("-" * 60)

            print(
                f"\nQuery embedding time: "
                f"{embedding_time * 1000:.2f} ms"
            )

            print(
                f"Vector retrieval time: "
                f"{retrieval_time * 1000:.2f} ms"
            )

    finally:

        client.close()


if __name__ == "__main__":
    main()
