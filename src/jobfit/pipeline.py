"""Part B, the online flow: resume PDF -> top-k job matches.

This is the glue the API calls. You build the pieces it needs in the modules
listed in the README (weeks 2 to 5), then wire them together here.

Flow:
    1. PDF bytes -> text                  (pdfplumber)
    2. text -> skills                     (your skill extractor)
    3. text -> embedding                  (sentence-transformers)
    4. embedding -> 100 nearest jobs      (FAISS)
    5. re-rank the 100                    (your re-ranker)
    6. top-k with score, reasons, gaps    (schemas.MatchResponse)
"""

from jobfit.schemas import MatchResponse


def match_resume(pdf_bytes: bytes, top_k: int = 10) -> MatchResponse:
    """Return the top_k jobs for one resume.

    TODO (week 5): implement this once the offline index and re-ranker exist.
    Until then the API answers 501 Not Implemented.
    """
    raise NotImplementedError("Pipeline not built yet: see README roadmap.")
