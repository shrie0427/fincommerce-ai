
from pathlib import Path

from src.ingestion import (
    load_documents,
    save_documents
)

from src.chunking import (
    chunk_documents,
    save_chunks
)

from build_embeddings import main as build_embeddings

from build_vector_db import main as build_vector_db


BASE_PATH = Path(__file__).resolve().parent

DOCUMENTS_PATH = BASE_PATH / "data" / "documents"

PROCESSED_PATH = BASE_PATH / "data" / "processed"


def main():

    print("=" * 60)
    print("FINCOMMERCE AI - KNOWLEDGE BASE UPDATE")
    print("=" * 60)

    # Step 1: Find research papers
    pdf_files = sorted(DOCUMENTS_PATH.glob("*.pdf"))

    if not pdf_files:
        raise ValueError("No research papers found.")

    print(f"\nResearch papers found: {len(pdf_files)}")

    # Step 2: Document ingestion
    print("\n[1/4] Extracting research documents...")

    documents = load_documents(DOCUMENTS_PATH)

    expected_sources = {
        pdf.name for pdf in pdf_files
    }

    extracted_sources = {
        document["source"] for document in documents
    }

    missing_sources = expected_sources - extracted_sources

    if missing_sources:
        raise ValueError(
            f"No text extracted from: {missing_sources}"
        )

    save_documents(
        documents,
        PROCESSED_PATH / "documents.json"
    )

    print(f"Extracted pages: {len(documents)}")

    # Step 3: Text chunking
    print("\n[2/4] Generating text chunks...")

    chunks = chunk_documents(
        documents,
        chunk_size=300,
        overlap=50
    )

    save_chunks(
        chunks,
        PROCESSED_PATH / "chunks.json"
    )

    print(f"Total chunks: {len(chunks)}")

    # Step 4: Embedding generation
    print("\n[3/4] Generating embeddings...")

    build_embeddings()

    # Step 5: Rebuild vector database
    print("\n[4/4] Updating Qdrant database...")

    build_vector_db()

    print("\n" + "=" * 60)
    print("KNOWLEDGE BASE UPDATE SUCCESSFUL")
    print("=" * 60)

    print(f"Total research papers: {len(pdf_files)}")
    print(f"Total extracted pages: {len(documents)}")
    print(f"Original text chunks: {len(chunks)}")

    print("\nRestart Streamlit to use the updated knowledge base.")


if __name__ == "__main__":
    main()
