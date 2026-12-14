
import time
import json

from src.vector_store import (
    get_client,
    get_collection_stats,
    COLLECTION_NAME
)

from src.retrieval import (
    retrieve,
    build_context
)


def main():

    print("=" * 60)
    print("FINCOMMERCE AI - RESEARCH ASSISTANT")
    print("PHASE 5: REUSABLE RETRIEVAL PIPELINE")
    print("=" * 60)

    client = get_client()

    try:

        if not client.collection_exists(COLLECTION_NAME):
            print("Run build_vector_db.py first.")
            return

        stats = get_collection_stats(client)

        print(f"\nCollection: {stats['collection_name']}")
        print(f"Available research chunks: {stats['total_points']}")
        print(f"Vector dimensions: {stats['vector_size']}")

        while True:

            query = input(
                "\nEnter your research question: "
            ).strip()

            if query.lower() in ["exit", "quit"]:
                print("Retrieval session completed.")
                break

            if not query:
                continue

            start_time = time.perf_counter()

            # Retrieve relevant research passages
            try:

                results = retrieve(
                    client=client,
                    query=query,
                    top_k=5
                )

            except ValueError as error:

                print(f"Invalid query: {error}")
                continue

            if not results:
                print("No relevant passages retrieved.")
                continue

            # Construct LLM-ready context
            context, citations = build_context(results)

            elapsed_time = (
                time.perf_counter() - start_time
            )

            print("\n" + "=" * 60)
            print("RETRIEVAL RESULTS")
            print("=" * 60)

            for result in results:

                print(f"\nRank: {result['rank']}")
                print(f"Source: {result['source']}")
                print(f"Page: {result['page']}")
                print(f"Score: {result['score']:.4f}")

                print("\nRetrieved passage:")
                print(result["text"][:300])

                print("-" * 60)

            print("\n" + "=" * 60)
            print("LLM-READY CONTEXT")
            print("=" * 60)

            print(context)

            print("\n" + "=" * 60)
            print("SOURCE CITATIONS")
            print("=" * 60)

            print(
                json.dumps(
                    citations,
                    indent=4,
                    ensure_ascii=False
                )
            )

            print("\nRETRIEVAL SUMMARY")
            print("-" * 60)

            print(f"Retrieved chunks: {len(results)}")
            print(f"Context words: {len(context.split())}")
            print(f"Total citations: {len(citations)}")

            print(
                f"Retrieval latency: "
                f"{elapsed_time * 1000:.2f} ms"
            )

            print("\nRetrieval pipeline successful!")

    finally:

        client.close()


if __name__ == "__main__":
    main()
