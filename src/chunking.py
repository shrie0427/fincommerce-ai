
from pathlib import Path
import json


def chunk_text(text, chunk_size=300, overlap=50):
    """Split text into overlapping word-based chunks."""

    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap.")

    words = text.split()
    chunks = []

    stride = chunk_size - overlap

    for start in range(0, len(words), stride):

        end = min(start + chunk_size, len(words))

        chunk_words = words[start:end]

        chunks.append({
            "text": " ".join(chunk_words),
            "start_word": start,
            "end_word": end,
            "word_count": len(chunk_words)
        })

        if end == len(words):
            break

    return chunks


def chunk_documents(documents, chunk_size=300, overlap=50):
    """Create chunks while preserving document metadata."""

    all_chunks = []

    for document in documents:

        text_chunks = chunk_text(
            document["text"],
            chunk_size=chunk_size,
            overlap=overlap
        )

        for index, chunk in enumerate(text_chunks, start=1):

            chunk_record = {
                "chunk_id": (
                    f"{document['document_id']}_chunk_{index}"
                ),
                "document_id": document["document_id"],
                "source": document["source"],
                "page": document["page"],
                "chunk_index": index,
                "text": chunk["text"],
                "word_count": chunk["word_count"],
                "start_word": chunk["start_word"],
                "end_word": chunk["end_word"]
            }

            all_chunks.append(chunk_record)

    return all_chunks


def save_chunks(chunks, output_path):
    """Save processed chunks to a JSON file."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nChunks saved to: {output_path}")
