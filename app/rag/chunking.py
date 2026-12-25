"""Cut document text into overlapping chunks of words, ready to embed.

The embedding model (bge-small) reads at most 512 tokens and silently cuts off the
rest. Measured on the TDS guide: 200 words with 40 overlap gave at most 394 tokens,
while 300 words reached 519 (section codes like "194DA" cost about 2 tokens a word).
So words are only a rough guide, and the ingest step counts real tokens too.
"""

from dataclasses import dataclass


def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    """Split text into chunks of at most `size` words.

    Each chunk starts with the last `overlap` words of the one before, so a sentence
    cut at a chunk edge is still whole in one of them. Stops as soon as a chunk
    holds the last word, so no chunk is made of overlap only.
    """
    # Bad settings would loop forever (step 0), wrap around (negative step) or
    # silently skip words (overlap < 0), so refuse them up front.
    if size < 1:
        raise ValueError(f"size must be at least 1, got {size}")
    if overlap < 0:
        raise ValueError(f"overlap can't be negative, got {overlap}")
    if overlap >= size:
        raise ValueError(
            f"overlap ({overlap}) must be smaller than size ({size}), "
            "or the next chunk would never move forward"
        )

    words = text.split()  # any whitespace: spaces, tabs, line breaks

    i = 0
    chunks = []
    while i < len(words):
        chunk = words[i : i + size]
        chunks.append(" ".join(chunk))

        if i + size >= len(words):  # this chunk reached (or ran past) the last word
            break
        i += size - overlap

    return chunks


@dataclass(frozen=True)
class PageChunk:
    """One chunk of one page, so an answer can say "see page 7"."""

    page: int  # counts from 1, like the PDF viewer
    index: int  # the chunk's position within its page, from 0
    text: str


def chunk_pages(pages: list[str], size: int, overlap: int) -> list[PageChunk]:
    """Chunk each page on its own, so every chunk knows its page.

    pages[0] is page 1. A blank page gives no chunks, but the pages after it keep
    their real numbers. Overlap never crosses from one page into the next.
    """
    page_chunks = []
    for page_number, page in enumerate(pages, start=1):
        for index, text in enumerate(chunk_words(page, size, overlap)):
            page_chunks.append(PageChunk(page=page_number, index=index, text=text))
    return page_chunks
