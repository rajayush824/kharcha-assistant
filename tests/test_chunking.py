"""Cutting document text into overlapping chunks of words.

Tests for app/rag/chunking.py.
"""

import pytest

from app.rag.chunking import PageChunk, chunk_pages, chunk_words

# --- the normal cases ----------------------------------------------------------


def test_short_text_fits_in_one_chunk():
    assert chunk_words("a b c", size=4, overlap=1) == ["a b c"]


def test_each_chunk_repeats_the_last_overlap_words_of_the_one_before():
    assert chunk_words("a b c d e f g h i j", size=4, overlap=1) == [
        "a b c d",
        "d e f g",
        "g h i j",
    ]


def test_the_last_chunk_can_be_shorter():
    assert chunk_words("a b c d e f g h", size=4, overlap=1) == [
        "a b c d",
        "d e f g",
        "g h",
    ]


def test_no_overlap_means_the_chunks_just_follow_each_other():
    assert chunk_words("a b c d e f", size=3, overlap=0) == ["a b c", "d e f"]


def test_stops_once_a_chunk_reaches_the_end():
    # Without this rule a last chunk "g" would appear: only overlap, nothing new.
    assert chunk_words("a b c d e f g", size=4, overlap=1) == ["a b c d", "d e f g"]


def test_stops_when_a_short_last_chunk_runs_past_the_end():
    # "e f g" is shorter than size but already holds the last word, so a chunk "g" would be only overlap.
    assert chunk_words("a b c d e f g", size=4, overlap=2) == [
        "a b c d",
        "c d e f",
        "e f g",
    ]


def test_line_breaks_tabs_and_repeated_spaces_become_single_spaces():
    # PDF text is full of these; they'd only waste tokens.
    assert chunk_words("a  b\n\nc\td", size=10, overlap=0) == ["a b c d"]


def test_a_long_text_loses_no_words():
    words = [f"w{i}" for i in range(1000)]

    chunks = chunk_words(" ".join(words), size=300, overlap=50)

    assert len(chunks) == 4  # starts at words 0, 250, 500, 750; the 4th reaches the end
    assert all(len(chunk.split()) <= 300 for chunk in chunks)
    assert {word for chunk in chunks for word in chunk.split()} == set(words)


# --- edge cases ----------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "   ", "\n\t\n"])
def test_empty_text_gives_no_chunks(text):
    assert chunk_words(text, size=4, overlap=1) == []


@pytest.mark.parametrize(
    ("size", "overlap"),
    [
        (0, 0),  # a chunk must hold at least one word
        (4, -1),  # overlap can't be negative
        (4, 4),  # overlap == size would never move forward: an endless loop
        (4, 5),  # overlap bigger than the chunk makes no sense
    ],
)
def test_impossible_settings_are_refused(size, overlap):
    with pytest.raises(ValueError):
        chunk_words("a b c d e f", size=size, overlap=overlap)


# --- chunk_pages: every chunk remembers its page -------------------


def test_each_chunk_remembers_its_page_counting_from_1():
    assert chunk_pages(["a b c", "d e f"], size=4, overlap=1) == [
        PageChunk(page=1, index=0, text="a b c"),
        PageChunk(page=2, index=0, text="d e f"),
    ]


def test_the_index_counts_chunks_within_a_page_and_restarts_on_the_next():
    # Also: page 2's chunk doesn't start with "g". Overlap never crosses a page.
    assert chunk_pages(["a b c d e f g", "h i"], size=4, overlap=1) == [
        PageChunk(page=1, index=0, text="a b c d"),
        PageChunk(page=1, index=1, text="d e f g"),
        PageChunk(page=2, index=0, text="h i"),
    ]


def test_an_empty_page_gives_no_chunks_but_later_pages_keep_their_real_number():
    # A blank page in the PDF is still a page: page 3 must stay "page 3" in citations.
    assert chunk_pages(["a b", "   ", "c d"], size=4, overlap=1) == [
        PageChunk(page=1, index=0, text="a b"),
        PageChunk(page=3, index=0, text="c d"),
    ]


def test_no_pages_gives_no_chunks():
    assert chunk_pages([], size=4, overlap=1) == []


def test_bad_settings_are_refused_for_pages_too():
    with pytest.raises(ValueError):
        chunk_pages(["a b c"], size=4, overlap=4)
