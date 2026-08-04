"""
HTML and XML ingestion module.

Owner:
    Intern 1

Responsibilities:
    - HTML parsing
    - XML parsing
    - Safe extraction
    - Content normalization
    - Source-unit generation
    - Citation locator generation

NOTE:
Shared contracts are intentionally not used yet because
Intern 2 has not finalized them.
"""

from __future__ import annotations

from pathlib import Path

from bs4 import BeautifulSoup
from defusedxml import ElementTree as DefusedET
def parse_html(file_path: str | Path) -> BeautifulSoup:
    """
    Parse an HTML file safely and return a BeautifulSoup object.

    Parameters
    ----------
    file_path : str | Path
        Path to the HTML file.

    Returns
    -------
    BeautifulSoup
        Parsed HTML document.
    """

    file_path = Path(file_path)

    with file_path.open("r", encoding="utf-8", errors="replace") as file:
        html_content = file.read()

    soup = BeautifulSoup(html_content, "lxml")

    return soup
def clean_html(soup: BeautifulSoup) -> BeautifulSoup:
    """
    Remove HTML elements that should never become part of the document
    content.
    """

    for tag in soup(["script", "style"]):
        tag.decompose()

    return soup
def extract_html_text(soup: BeautifulSoup) -> list[str]:
    """
    Extract meaningful text from an HTML document while preserving
    document order.
    """

    extracted_content: list[str] = []

    allowed_tags = [
        "h1", "h2", "h3", "h4", "h5", "h6",
        "p",
        "li",
        "a",
    ]

    for element in soup.find_all(allowed_tags):

        text = element.get_text(separator=" ", strip=True)

        if text:
            extracted_content.append(text)

    return extracted_content