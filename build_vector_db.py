
from pathlib import Path
from collections import Counter

import json
import time
import numpy as np

from src.embeddings import MODEL_NAME

from src.vector_store import (
    VECTOR_SIZE,
    DB_PATH,
    get_client,
    create_collection,
    insert_embeddings,
    get_collection_stats
)


def main():

    print("=" * 60)
    print("FINCOMMERCE AI - RESEARCH ASSISTANT")
    print("PHASE 4: VECTOR DATABASE")
    print("=" * 60)

    start_time = time.perf_counter()

    base_path = Path(__file__).resolve().parent

    processed_path = base_path / "data" / "processed"

    # Load saved embeddings
    embeddings = np.load(
        processed_path / "embeddings.npy"
    )

    # Load corresponding metadata
    with open(
        processed_path / "embedding_chunks.json",
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    # Load embedding configuration
    with open(
        processed_path / "embedding_config.json",
        "r",
        encoding="utf-8"
    ) as file:

        config = json.load(file)

    print(f"\nLoaded embeddings: {embeddings.shape}")
    print(f"Loaded chunks: {len(chunks)}")
    print(f"Embedding model: {config['model_name']}")

    # Validate the input data
    if not chunks:
        raise ValueError("No chunks found.")

    if embeddings.shape != (len(chunks), VECTOR_SIZE):
        raise ValueError("Embeddings and metadata do not match.")

    if config["model_name"] != MODEL_NAME:
        raise ValueError("Embedding model mismatch.")

    if config["number_of_embeddings"] != len(chunks):
        raise ValueError("Embedding count mismatch.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Invalid embedding values.")

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs found.")

    print("\nInput validation successful.")

    # Connect to Qdrant
    client = get_client()

    try:

        # Build a fresh research collection
        create_collection(client, rebuild=True)

        print("\nInserting embeddings into Qdrant...")

        inserted = insert_embeddings(
            client,
            embeddings,
            chunks,
            batch_size=100
        )

        # Verify database contents
        stats = get_collection_stats(client)

        if stats["total_points"] != len(chunks):
            raise ValueError("Database point count mismatch.")

        elapsed = time.perf_counter() - start_time

        print("\n" + "=" * 60)
        print("VECTOR DATABASE SUMMARY")
        print("=" * 60)

        print(f"Collection: {stats['collection_name']}")
        print(f"Inserted points: {inserted}")
        print(f"Stored points: {stats['total_points']}")
        print(f"Vector dimensions: {stats['vector_size']}")
        print(f"Distance metric: {stats['distance']}")
        print(f"Database location: {DB_PATH}")
        print(f"Total runtime: {elapsed:.2f} seconds")

        source_counts = Counter(
            chunk["source"] for chunk in chunks
        )

        print(f"\nTotal research papers: {len(source_counts)}")

        print("\nPOINTS PER RESEARCH PAPER")
        print("-" * 60)

        for source, count in sorted(source_counts.items()):
            print(f"{source}: {count} points")

        print("\nVector database created successfully!")

    finally:

        client.close()


if __name__ == "__main__":
    main()
