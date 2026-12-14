
from openai import OpenAIError

from src.vector_store import (
    get_client,
    get_collection_stats,
    COLLECTION_NAME
)

from src.generation import get_llm_client
from src.rag_pipeline import rag_pipeline


def main():

    print("=" * 60)
    print("FINCOMMERCE AI - RESEARCH ASSISTANT")
    print("PHASE 6: BASELINE RAG")
    print("=" * 60)

    # Initialise the LLM configuration
    _, model, provider = get_llm_client()

    print(f"\nLLM provider: {provider}")
    print(f"LLM model: {model}")

    # Connect to Qdrant
    client = get_client()

    try:

        if not client.collection_exists(COLLECTION_NAME):
            print("Run build_vector_db.py first.")
            return

        stats = get_collection_stats(client)

        print(f"Collection: {stats['collection_name']}")
        print(f"Research chunks: {stats['total_points']}")

        print("\nResearch assistant is ready!")
        print("Type 'exit' to stop the application.")

        while True:

            question = input(
                "\nAsk a research question: "
            ).strip()

            if question.lower() in ["exit", "quit"]:
                print("Research session completed.")
                break

            if not question:
                continue

            print("\nRetrieving and analysing research...")

            try:

                response = rag_pipeline(
                    client=client,
                    question=question,
                    top_k=5
                )

            except (OpenAIError, ValueError, RuntimeError) as error:

                print(
                    f"Request failed ({type(error).__name__})."
                )
                print(
                    "Check your query, LLM configuration, "
                    "billing or local model connection."
                )
                continue

            print("\n" + "=" * 60)
            print("RESEARCH ANSWER")
            print("=" * 60)

            print(response["answer"])

            print("\n" + "=" * 60)
            print("SOURCE CITATIONS")
            print("=" * 60)

            if response["sources"]:

                for source in response["sources"]:

                    print(
                        f"\n[{source['citation_id']}] "
                        f"{source['source']}"
                    )

                    print(f"Page: {source['page']}")
                    print(f"Chunk: {source['chunk_id']}")
                    print(f"Similarity: {source['score']:.4f}")

            else:

                print("No validated source citations.")

            print("\n" + "=" * 60)
            print("PERFORMANCE METRICS")
            print("=" * 60)

            metrics = response["metrics"]

            print(f"Status: {response['status']}")

            print(
                f"Retrieved chunks: "
                f"{metrics['retrieved_count']}"
            )

            print(
                f"Citations: "
                f"{metrics['citation_count']}"
            )

            print(
                f"Retrieval time: "
                f"{metrics['retrieval_time_ms']} ms"
            )

            print(
                f"Generation time: "
                f"{metrics['generation_time_ms']} ms"
            )

            print(
                f"Total response time: "
                f"{metrics['total_time_ms']} ms"
            )

    finally:

        client.close()


if __name__ == "__main__":
    main()
