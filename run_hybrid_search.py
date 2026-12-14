
import time

from src.vector_store import get_client

from src.hybrid_retrieval import (
    build_bm25,
    hybrid_retrieve
)


def main():

    print("=" * 60)
    print("FINCOMMERCE AI - HYBRID SEARCH")
    print("=" * 60)

    client = get_client()

    try:

        build_bm25()

        print("\nHybrid retrieval is ready!")
        print("Type 'exit' to stop.")

        while True:

            query = input(
                "\nEnter your research question: "
            ).strip()

            if query.lower() in ["exit", "quit"]:
                break

            if not query:
                continue

            start = time.perf_counter()

            results = hybrid_retrieve(
                client=client,
                query=query,
                top_k=5,
                candidate_k=20,
                rrf_k=60
            )

            elapsed = time.perf_counter() - start

            print("\nHYBRID RETRIEVAL RESULTS")
            print("=" * 60)

            for result in results:

                print(f"\nRank: {result['rank']}")
                print(f"Source: {result['source']}")
                print(f"Page: {result['page']}")

                print(
                    f"Dense rank: {result['dense_rank']}"
                )

                print(
                    f"BM25 rank: {result['sparse_rank']}"
                )

                print(
                    f"RRF score: {result['rrf_score']:.6f}"
                )

                print("\nRetrieved passage:")
                print(result["text"][:400])

                print("-" * 60)

            print(f"\nRetrieved chunks: {len(results)}")

            print(
                f"Retrieval latency: "
                f"{elapsed * 1000:.2f} ms"
            )

            print("\nHybrid retrieval successful!")

    finally:

        client.close()


if __name__ == "__main__":
    main()
