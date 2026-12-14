
from openai import OpenAIError

from src.vector_store import get_client
from src.hybrid_retrieval import build_bm25

from src.reranker import (
    load_reranker,
    advanced_retrieve
)

from src.rag_pipeline import rag_pipeline


def main():

    print("=" * 60)
    print("FINCOMMERCE AI - RESEARCH ASSISTANT")
    print("PHASE 8: ADVANCED HYBRID RAG")
    print("=" * 60)

    client = get_client()

    try:

        build_bm25()
        load_reranker()

        print("\nRetrieval architecture:")
        print("BGE + Qdrant + BM25 + RRF + Cross-Encoder")

        print("\nAdvanced RAG assistant is ready!")
        print("Type 'exit' to stop.")

        while True:

            question = input(
                "\nAsk a research question: "
            ).strip()

            if question.lower() in ["exit", "quit"]:
                break

            if not question:
                continue

            print("\nRetrieving and analysing research...")

            try:

                response = rag_pipeline(
                    client=client,
                    question=question,
                    top_k=5,
                    retriever=advanced_retrieve
                )

            except (
                OpenAIError,
                ValueError,
                RuntimeError
            ) as error:

                print(
                    f"Request failed: "
                    f"{type(error).__name__}"
                )

                print(
                    "Check your model, database "
                    "and LLM configuration."
                )

                continue

            print("\n" + "=" * 60)
            print("RESEARCH ANSWER")
            print("=" * 60)

            print(response["answer"])

            print("\n" + "=" * 60)
            print("SOURCE CITATIONS")
            print("=" * 60)

            for source in response["sources"]:

                print(
                    f"\n[{source['citation_id']}] "
                    f"{source['source']}"
                )

                print(f"Page: {source['page']}")

                print(
                    f"Cross-encoder score: "
                    f"{source['score']:.4f}"
                )

            if not response["sources"]:
                print("No validated source citations.")

            print("\n" + "=" * 60)
            print("RETRIEVAL DIAGNOSTICS")
            print("=" * 60)

            for chunk in response["retrieved_chunks"]:

                print(f"\nFinal rank: {chunk['rank']}")

                print(
                    f"Previous RRF rank: "
                    f"{chunk['previous_rank']}"
                )

                print(f"Source: {chunk['source']}")
                print(f"Page: {chunk['page']}")

                print(
                    f"Dense rank: "
                    f"{chunk['dense_rank']}"
                )

                print(
                    f"BM25 rank: "
                    f"{chunk['sparse_rank']}"
                )

                print(
                    f"RRF score: "
                    f"{chunk['rrf_score']:.6f}"
                )

                print(
                    f"Cross-encoder score: "
                    f"{chunk['reranker_score']:.4f}"
                )

            print("\n" + "=" * 60)
            print("PERFORMANCE METRICS")
            print("=" * 60)

            print(f"Status: {response['status']}")

            for metric, value in response["metrics"].items():

                print(f"{metric}: {value}")

    finally:

        client.close()


if __name__ == "__main__":
    main()
