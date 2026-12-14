
from pathlib import Path
import json
import time

import numpy as np

from src.embeddings import (
    MODEL_NAME,
    load_model,
    prepare_chunks,
    generate_embeddings
)


def main():

    print("=" * 60)
    print("FINCOMMERCE AI - RESEARCH ASSISTANT")
    print("PHASE 3: EMBEDDING GENERATION")
    print("=" * 60)

    start_time = time.perf_counter()

    base_path = Path(__file__).resolve().parent

    processed_path = base_path / "data" / "processed"

    input_path = processed_path / "chunks.json"

    embeddings_path = processed_path / "embeddings.npy"

    metadata_path = processed_path / "embedding_chunks.json"

    config_path = processed_path / "embedding_config.json"

    # Load chunks
    with open(input_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        raise ValueError("No chunks found.")

    print(f"\nOriginal chunks loaded: {len(chunks)}")

    # Load embedding model
    model = load_model()

    # Check and prepare chunks
    prepared_chunks = prepare_chunks(chunks)

    print(f"Prepared chunks: {len(prepared_chunks)}")

    print(
        "Additional chunks from token splitting:",
        len(prepared_chunks) - len(chunks)
    )

    texts = [
        chunk["text"] for chunk in prepared_chunks
    ]

    # Generate embeddings
    print("\nGenerating embeddings...")

    embeddings = generate_embeddings(
        texts,
        batch_size=32
    )

    # Validate embeddings
    expected_shape = (len(prepared_chunks), 384)

    if embeddings.shape != expected_shape:
        raise ValueError("Unexpected embedding dimensions.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Invalid embedding values.")

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError("Embeddings are not normalised.")

    chunk_ids = [
        chunk["chunk_id"] for chunk in prepared_chunks
    ]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs found.")

    # Save numerical vectors
    np.save(embeddings_path, embeddings)

    # Save corresponding chunk metadata
    with open(metadata_path, "w", encoding="utf-8") as file:

        json.dump(
            prepared_chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Save model configuration
    config = {
        "model_name": MODEL_NAME,
        "embedding_dimension": embeddings.shape[1],
        "number_of_embeddings": len(embeddings),
        "max_tokens": model.max_seq_length,
        "normalized": True,
        "dtype": str(embeddings.dtype)
    }

    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)

    elapsed_time = time.perf_counter() - start_time

    # Display summary
    print("\n" + "=" * 60)
    print("EMBEDDING SUMMARY")
    print("=" * 60)

    print(f"Model: {MODEL_NAME}")
    print(f"Total embeddings: {len(embeddings)}")
    print(f"Embedding dimensions: {embeddings.shape[1]}")
    print(f"Embedding matrix shape: {embeddings.shape}")
    print(f"Data type: {embeddings.dtype}")

    print(f"Minimum vector norm: {norms.min():.6f}")
    print(f"Maximum vector norm: {norms.max():.6f}")

    print(
        f"Maximum chunk tokens: "
        f"{max(c['token_count'] for c in prepared_chunks)}"
    )

    print(f"Memory usage: {embeddings.nbytes / 1024**2:.2f} MB")

    print(f"Total runtime: {elapsed_time:.2f} seconds")

    print("\nSAMPLE EMBEDDING")
    print("-" * 60)

    print(f"Chunk ID: {prepared_chunks[0]['chunk_id']}")
    print(f"Source: {prepared_chunks[0]['source']}")

    print("\nFirst 10 vector dimensions:")
    print(embeddings[0][:10])

    print(f"\nEmbeddings saved to: {embeddings_path}")
    print(f"Metadata saved to: {metadata_path}")
    print(f"Configuration saved to: {config_path}")

    print("\nEmbedding generation completed successfully!")


if __name__ == "__main__":
    main()
