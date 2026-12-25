"""Get clean text out of a PDF, one string per page.

Two problems found in the TDS guide, and what this file does about them:

- Ligatures: the PDF stores "fi" and "ffi" as single characters ("ﬁ", "ﬃ"), in 536
  words. bge's tokenizer turns "Certiﬁcate" into 4 junk pieces and "oﬃces" into
  [UNK] (unknown), so search couldn't match them. NFKC normalisation (a standard
  Unicode clean-up) turns them back into normal letters.
- The website's print header and footer on every page: noise in every chunk.
"""

import re
import unicodedata
from pathlib import Path

from pypdf import PdfReader

# The incometaxindia.gov.in print layout. pypdf puts all of it at the bottom of each
# page; pdftotext puts the first two lines at the top. So we look at both ends.
SITE_BOILERPLATE = (
    re.compile(r"Income Tax Department"),
    re.compile(r"Ministry of Finance, Government of India"),
    re.compile(
        r"Downloaded/Printed from www\.incometaxindia\.gov\.in( Page \d+ of \d+)?"
    ),
    re.compile(r"Page \d+ of \d+"),
)
# Only lines this close to the top or bottom of a page can be boilerplate.
EDGE_LINES = 4


def read_pages(path: Path) -> list[str]:
    """The raw text of each page, in order: pages[0] is page 1."""
    # A page with no text (only an image) gives None; keep it as "" so numbering stays right.
    return [page.extract_text() or "" for page in PdfReader(path).pages]


def clean_page(text: str) -> str:
    """Fix ligatures, drop blank lines, and drop the site's header and footer.

    A line is dropped only if it is near the top or bottom AND fully matches a known
    header/footer line. "Drop lines that repeat a lot" would also delete real content:
    "Prosecution under Section 276B." appears 22 times in this PDF.
    """
    normalised = unicodedata.normalize("NFKC", text)
    lines = [line.strip() for line in normalised.splitlines() if line.strip()]
    first_bottom_edge = len(lines) - EDGE_LINES
    kept = [
        line
        for position, line in enumerate(lines)
        if not (
            (position < EDGE_LINES or position >= first_bottom_edge)
            and _is_boilerplate(line)
        )
    ]
    return "\n".join(kept)


def _is_boilerplate(line: str) -> bool:
    return any(pattern.fullmatch(line) for pattern in SITE_BOILERPLATE)
