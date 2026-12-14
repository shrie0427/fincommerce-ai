
from pathlib import Path
from collections import Counter
import json

from src.chunking import chunk_documents, save_chunks


def main():

    print("=" * 60)
    print("FINCOMMERCE AI - RESEARCH ASSISTANT")
    print("PHASE 2: TEXT CHUNKING")
    print("=" * 60)

    base_path = Path(__file__).resolve().parent

    input_path = (
        base_path / "data" / "processed" / "documents.json"
    )

    output_path = (
        base_path / "data" / "processed" / "chunks.json"
    )

    # Load previously extracted documents
    with open(input_path, "r", encoding="utf-8") as file:
        documents = json.load(file)

    print(f"\nLoaded document pages: {len(documents)}")

    # Chunking configuration
    chunk_size = 300
    overlap = 50

    print(f"Chunk size: {chunk_size} words")
    print(f"Chunk overlap: {overlap} words")

    # Generate chunks
    chunks = chunk_documents(
        documents,
        chunk_size=chunk_size,
        overlap=overlap
    )

    if not chunks:
        print("No chunks generated. Check documents.json.")
        return

    # Calculate statistics
    total_chunks = len(chunks)

    total_words = sum(
        chunk["word_count"] for chunk in chunks
    )

    average_chunk_size = total_words / total_chunks

    unique_sources = set(
        chunk["source"] for chunk in chunks
    )

    # Save chunks
    save_chunks(chunks, output_path)

    # Display summary
    print("\n" + "=" * 60)
    print("CHUNKING SUMMARY")
    print("=" * 60)

    print(f"Research papers: {len(unique_sources)}")
    print(f"Original document pages: {len(documents)}")
    print(f"Total chunks generated: {total_chunks}")
    print(f"Average chunk size: {average_chunk_size:.2f} words")
    print(f"Total chunk words: {total_words:,}")

    # Display chunks per research paper
    print("\nCHUNKS PER RESEARCH PAPER")
    print("-" * 60)

    source_counts = Counter(
        chunk["source"] for chunk in chunks
    )

    for source, count in sorted(source_counts.items()):
        print(f"{source}: {count} chunks")

    # Display a sample chunk
    print("\nSAMPLE CHUNK")
    print("-" * 60)

    sample = chunks[0]

    print(f"Chunk ID: {sample['chunk_id']}")
    print(f"Source: {sample['source']}")
    print(f"Page: {sample['page']}")
    print(f"Word count: {sample['word_count']}")

    print("\nChunk text:")
    print(sample["text"][:500])

    print("\nText chunking completed successfully!")

    if len(unique_sources) != 14:
        print("Warning: Not all 14 papers are represented.")


if __name__ == "__main__":
    main()
