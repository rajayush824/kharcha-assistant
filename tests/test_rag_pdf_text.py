"""Reading and cleaning PDF pages for RAG."""

from pathlib import Path

import pytest

from app.rag.pdf_text import clean_page, read_pages

# Gitignored: saved by hand (see README, step 10), so a fresh clone won't have it.
TDS_GUIDE = Path("data/rag/tds-guide.pdf")

# How pypdf reads the bottom of a page of the TDS guide: the header lands at the
# bottom too, and the footer is one line.
PYPDF_PAGE = """• TDS Certiﬁcate: Form 16A must be issued.
Penalties for Non-Compliance
Income Tax Department
Ministry of Finance, Government of India
Downloaded/Printed from www.incometaxindia.gov.in Page 3 of 44"""


def test_ligatures_become_normal_letters():
    # "ﬁ" is one character; bge's tokenizer can't read it as "f" + "i".
    assert clean_page("Certiﬁcate for oﬃces") == "Certificate for offices"


def test_the_header_and_footer_are_dropped_where_pypdf_puts_them():
    assert clean_page(PYPDF_PAGE) == (
        "• TDS Certificate: Form 16A must be issued.\nPenalties for Non-Compliance"
    )


def test_the_header_and_footer_are_dropped_at_the_top_too():
    # pdftotext's layout: header at the top, footer split over two lines at the bottom.
    page = (
        "Income Tax Department\nMinistry of Finance, Government of India\n"
        "Introduction\nTDS is deducted at source.\n"
        "Downloaded/Printed from www.incometaxindia.gov.in\nPage 3 of 44"
    )
    assert clean_page(page) == "Introduction\nTDS is deducted at source."


def test_a_header_line_in_the_middle_of_a_page_is_kept():
    # Only the edges can be boilerplate; the middle of a page is real content.
    middle = ["line"] * 5 + ["Income Tax Department"] + ["line"] * 5
    assert "Income Tax Department" in clean_page("\n".join(middle)).splitlines()


def test_repeated_real_content_is_kept():
    # This bullet appears 22 times in the PDF. It must not be treated as noise.
    page = "o Prosecution under Section 276B.\n" + PYPDF_PAGE
    assert clean_page(page).startswith("o Prosecution under Section 276B.")


def test_blank_lines_and_edge_spaces_are_dropped():
    assert clean_page("  a b  \n\n   \nc\n") == "a b\nc"


def test_an_empty_page_stays_empty():
    assert clean_page("") == ""


@pytest.mark.skipif(
    not TDS_GUIDE.exists(), reason="data/rag/tds-guide.pdf not downloaded"
)
def test_the_real_tds_guide_has_44_pages_and_cleans_to_plain_text():
    pages = read_pages(TDS_GUIDE)
    assert len(pages) == 44
    assert "Page 3 of 44" in pages[2]  # pages[2] is page 3

    cleaned = clean_page(pages[2])
    assert "Page 3 of 44" not in cleaned
    assert "Ministry of Finance" not in cleaned
    assert "ﬁ" not in cleaned
    assert "Certificate" in cleaned
