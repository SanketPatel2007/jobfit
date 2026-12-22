"""Read the text of an uploaded resume."""

import io

import pdfplumber

MIN_RESUME_WORDS = 30


class ResumeError(ValueError):
    """The upload cannot be used. The message is written for the person who uploaded it."""


def pdf_to_text(pdf_bytes: bytes) -> str:
    """Extract text in memory. Nothing is written to disk."""
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    except Exception as exc:  # pdfplumber raises many different types for broken files
        raise ResumeError("This file could not be read as a PDF.") from exc

    if len(text.split()) < MIN_RESUME_WORDS:
        raise ResumeError(
            "Almost no text was found. Scanned images do not work, so please upload a PDF "
            "exported from Word, Google Docs or LaTeX."
        )
    return text
