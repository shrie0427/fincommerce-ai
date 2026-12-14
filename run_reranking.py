
import time

from src.vector_store import get_client

from src.hybrid_retrieval import hybrid_retrieve

from src.reranker import (
    load_reranker,
    rerank
)


def main():

    print("=" * 60)
    print("FINCOMMERCE AI - CROSS-ENCODER RERANKING")
    print("=" * 60)

    client = get_client()

    try:

        load_reranker()

        print("\nReranking system is ready!")
        print("Type 'exit' to stop.")

        while True:

            query = input(
                "\nEnter your research question: "
            ).strip()

            if query.lower() in ["exit", "quit"]:
                break

            if not query:
                continue

            # Stage 1: Hybrid retrieval
            start = time.perf_counter()

            candidates = hybrid_retrieve(
                client=client,
                query=query,
                top_k=10,
                candidate_k=20
            )

            hybrid_time = time.perf_counter() - start

            print("\nBEFORE RERANKING")
            print("=" * 60)

            for document in candidates:

                print(
                    f"Rank {document['rank']}: "
                    f"{document['source']} "
                    f"| Page {document['page']} "
                    f"| RRF: {document['rrf_score']:.6f}"
                )

            # Stage 2: Cross-encoder reranking
            start = time.perf_counter()

            results = rerank(
                query=query,
                documents=candidates,
                top_k=5
            )

            reranking_time = (
                time.perf_counter() - start
            )

            print("\nAFTER RERANKING")
            print("=" * 60)

            for document in results:

                print(f"\nNew rank: {document['rank']}")

                print(
                    f"Previous rank: "
                    f"{document['previous_rank']}"
                )

                print(f"Source: {document['source']}")
                print(f"Page: {document['page']}")

                print(
                    f"RRF score: "
                    f"{document['rrf_score']:.6f}"
                )

                print(
                    f"Cross-encoder score: "
                    f"{document['reranker_score']:.4f}"
                )

                print("\nRetrieved passage:")
                print(document["text"][:400])

                print("-" * 60)

            print("\nPERFORMANCE SUMMARY")
            print("=" * 60)

            print(f"Candidates: {len(candidates)}")
            print(f"Final passages: {len(results)}")

            print(
                f"Hybrid retrieval: "
                f"{hybrid_time * 1000:.2f} ms"
            )

            print(
                f"Reranking: "
                f"{reranking_time * 1000:.2f} ms"
            )

            print(
                f"Total retrieval: "
                f"{(hybrid_time + reranking_time) * 1000:.2f} ms"
            )

            print("\nReranking completed successfully!")

    finally:

        client.close()


if __name__ == "__main__":
    main()
