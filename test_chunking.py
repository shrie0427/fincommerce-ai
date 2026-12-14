
from src.chunking import chunk_text


def test_chunk_size():

    text = " ".join(["word"] * 800)

    chunks = chunk_text(
        text,
        chunk_size=300,
        overlap=50
    )

    assert len(chunks) == 3

    assert all(
        chunk["word_count"] <= 300
        for chunk in chunks
    )


def test_overlap():

    text = " ".join(
        f"word{i}" for i in range(800)
    )

    chunks = chunk_text(text, 300, 50)

    first_chunk = chunks[0]["text"].split()
    second_chunk = chunks[1]["text"].split()

    assert first_chunk[-50:] == second_chunk[:50]


def test_empty_text():

    assert chunk_text("") == []


def test_short_text():

    chunks = chunk_text("This is a short document.")

    assert len(chunks) == 1
    assert chunks[0]["word_count"] == 5


def test_exact_chunk_size():

    text = " ".join(["word"] * 300)

    assert len(chunk_text(text, 300, 50)) == 1
