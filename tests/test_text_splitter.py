from src.text_splitter import PageTextInput, split_page_texts, split_text


def test_split_text_returns_overlapping_chunks():
    text = "a" * 2500
    chunks = split_text(text, chunk_size=1000, overlap=100)

    assert len(chunks) == 3
    assert chunks[0].start_char == 0
    assert chunks[1].start_char == 900
    assert chunks[2].start_char == 1800


def test_split_text_handles_empty_input():
    assert split_text("   \n\n") == []


def test_split_page_texts_tracks_source_pages():
    pages = [
        PageTextInput(page_number=1, text="alpha " * 80),
        PageTextInput(page_number=2, text="beta " * 80),
    ]

    chunks = split_page_texts(pages, chunk_size=220, overlap=40)

    assert chunks
    assert chunks[0].page_numbers == (1,)
    assert chunks[-1].page_numbers == (2,)
    assert any(chunk.page_numbers == (1, 2) for chunk in chunks)
