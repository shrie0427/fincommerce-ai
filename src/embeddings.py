
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "BAAI/bge-small-en-v1.5"

QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
)


@lru_cache(maxsize=1)
def load_model():
    """Load the embedding model once per process."""

    print(f"\nLoading embedding model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    print(f"Device: {model.device}")
    print(f"Maximum tokens: {model.max_seq_length}")

    return model


def count_tokens(text):
    """Count tokens without truncating the input."""

    model = load_model()

    tokens = model.tokenizer(
        text,
        add_special_tokens=True,
        truncation=False,
        verbose=False
    )

    return len(tokens["input_ids"])


def prepare_chunks(chunks):
    """Split oversized chunks to prevent token truncation."""

    model = load_model()
    prepared = []

    def split_chunk(chunk):

        token_count = count_tokens(chunk["text"])

        if token_count <= model.max_seq_length:

            prepared.append({
                **chunk,
                "token_count": token_count
            })

            return

        words = chunk["text"].split()

        if len(words) < 2:
            raise ValueError(
                f"Cannot split chunk: {chunk['chunk_id']}"
            )

        midpoint = len(words) // 2

        parts = [
            words[:midpoint],
            words[midpoint:]
        ]

        start_word = chunk["start_word"]

        for index, part in enumerate(parts, start=1):

            new_chunk = {
                **chunk,
                "chunk_id": (
                    f"{chunk['chunk_id']}_part_{index}"
                ),
                "text": " ".join(part),
                "word_count": len(part),
                "start_word": start_word,
                "end_word": start_word + len(part)
            }

            split_chunk(new_chunk)

            start_word += len(part)

    for chunk in chunks:
        split_chunk(chunk)

    return prepared


def generate_embeddings(texts, batch_size=32):
    """Convert document passages into normalised vectors."""

    model = load_model()

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return embeddings.astype(np.float32)


def embed_query(query):
    """Convert a search query into a normalised vector."""

    model = load_model()

    query_text = QUERY_PREFIX + query

    if count_tokens(query_text) > model.max_seq_length:
        raise ValueError("Search query exceeds token limit.")

    embedding = model.encode(
        [query_text],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return embedding[0].astype(np.float32)
