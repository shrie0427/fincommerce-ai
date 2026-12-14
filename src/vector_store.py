
from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

import numpy as np

from qdrant_client import QdrantClient, models


BASE_PATH = Path(__file__).resolve().parent.parent

DB_PATH = BASE_PATH / "data" / "qdrant_db"

COLLECTION_NAME = "fincommerce_research"

VECTOR_SIZE = 384


def get_client():
    """Connect to the local persistent Qdrant database."""

    DB_PATH.mkdir(parents=True, exist_ok=True)

    client = QdrantClient(
        path=str(DB_PATH)
    )

    return client


def create_collection(client, rebuild=False):
    """Create a collection for research paper embeddings."""

    exists = client.collection_exists(
        collection_name=COLLECTION_NAME
    )

    if exists and rebuild:
        client.delete_collection(
            collection_name=COLLECTION_NAME
        )

        exists = False

    if not exists:

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE
            )
        )

        print(f"Collection created: {COLLECTION_NAME}")

    else:
        print(f"Collection already exists: {COLLECTION_NAME}")


def insert_embeddings(
    client,
    embeddings,
    chunks,
    batch_size=100
):
    """Insert vectors and corresponding metadata."""

    if embeddings.shape != (len(chunks), VECTOR_SIZE):
        raise ValueError("Embedding and metadata mismatch.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Invalid embedding values.")

    points = []

    for embedding, chunk in zip(embeddings, chunks):

        point_id = str(
            uuid5(NAMESPACE_URL, chunk["chunk_id"])
        )

        point = models.PointStruct(
            id=point_id,
            vector=embedding.tolist(),
            payload=chunk
        )

        points.append(point)

    # Insert points in batches
    for start in range(0, len(points), batch_size):

        batch = points[start:start + batch_size]

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=batch,
            wait=True
        )

        inserted = min(start + batch_size, len(points))

        print(f"Inserted: {inserted}/{len(points)}")

    return len(points)


def search_vectors(
    client,
    query_vector,
    top_k=5,
    source=None
):
    """Retrieve semantically relevant research passages."""

    query_filter = None

    if source is not None:

        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="source",
                    match=models.MatchValue(
                        value=source
                    )
                )
            ]
        )

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector.tolist(),
        query_filter=query_filter,
        limit=top_k,
        with_payload=True,
        with_vectors=False
    )

    results = []

    for point in response.points:

        results.append({
            **point.payload,
            "point_id": str(point.id),
            "score": float(point.score)
        })

    return results


def get_collection_stats(client):
    """Return basic vector database statistics."""

    info = client.get_collection(
        collection_name=COLLECTION_NAME
    )

    total_points = client.count(
        collection_name=COLLECTION_NAME,
        exact=True
    ).count

    return {
        "collection_name": COLLECTION_NAME,
        "total_points": total_points,
        "vector_size": info.config.params.vectors.size,
        "distance": info.config.params.vectors.distance.value
    }
