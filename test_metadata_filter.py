
from src.embeddings import embed_query

from src.vector_store import (
    get_client,
    search_vectors
)


def main():

    client = get_client()

    try:

        query = input("Enter research question: ").strip()

        source = input(
            "Enter exact PDF filename: "
        ).strip()

        query_vector = embed_query(query)

        results = search_vectors(
            client,
            query_vector,
            top_k=3,
            source=source
        )

        if not results:
            print("No matching research passages found.")
            return

        assert all(
            result["source"] == source
            for result in results
        )

        print("\nFILTERED SEARCH RESULTS")
        print("=" * 60)

        for rank, result in enumerate(results, start=1):

            print(f"\nRank: {rank}")
            print(f"Source: {result['source']}")
            print(f"Page: {result['page']}")
            print(f"Score: {result['score']:.4f}")

            print(result["text"][:400])

        print("\nMetadata filtering successful!")

    finally:

        client.close()


if __name__ == "__main__":
    main()
