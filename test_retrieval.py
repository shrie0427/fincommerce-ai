
import pytest

from src.retrieval import (
    preprocess_query,
    retrieve,
    build_context
)


def test_preprocess_query():

    query = "  How   does BNPL work?  "

    result = preprocess_query(query)

    assert result == "How does BNPL work?"


def test_empty_query():

    with pytest.raises(ValueError):

        preprocess_query("   ")


def test_invalid_top_k():

    with pytest.raises(ValueError):

        retrieve(
            client=None,
            query="Research question",
            top_k=0
        )


def test_retrieve(monkeypatch):

    sample_result = {
        "chunk_id": "test_chunk_1",
        "source": "research.pdf",
        "page": 3,
        "text": "Sample research content.",
        "score": 0.85
    }

    monkeypatch.setattr(
        "src.retrieval.embed_query",
        lambda query: [0.1, 0.2]
    )

    def mock_search(
        client,
        query_vector,
        top_k,
        source
    ):

        assert top_k == 5
        assert source == "research.pdf"

        return [sample_result]

    monkeypatch.setattr(
        "src.retrieval.search_vectors",
        mock_search
    )

    results = retrieve(
        client=None,
        query="Research question",
        top_k=5,
        source="research.pdf"
    )

    assert len(results) == 1
    assert results[0]["rank"] == 1
    assert results[0]["source"] == "research.pdf"


def test_build_context():

    results = [
        {
            "chunk_id": "test_chunk_1",
            "source": "research.pdf",
            "page": 3,
            "text": "Machine learning improves prediction.",
            "score": 0.85
        }
    ]

    context, citations = build_context(results)

    assert "[S1]" in context
    assert "Machine learning" in context
    assert citations["S1"]["source"] == "research.pdf"
    assert citations["S1"]["page"] == 3


def test_empty_context():

    context, citations = build_context([])

    assert context == ""
    assert citations == {}
