from src.text_splitter import split_text


def test_split_text_returns_overlapping_chunks():
    text = "a" * 2500
    chunks = split_text(text, chunk_size=1000, overlap=100)

    assert len(chunks) == 3
    assert chunks[0].start_char == 0
    assert chunks[1].start_char == 900
    assert chunks[2].start_char == 1800


def test_split_text_handles_empty_input():
    assert split_text("   \n\n") == []

