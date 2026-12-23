"""FastAPI backend. It checks the upload and hands it to jobfit.pipeline."""

from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from jobfit import __version__
from jobfit.pipeline import match_resume
from jobfit.resume import ResumeError
from jobfit.schemas import MatchResponse

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB

app = FastAPI(
    title="JobFit API",
    version=__version__,
    description="Upload a resume PDF, get ranked job matches with a skill gap.",
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/match", response_model=MatchResponse)
def match(
    file: Annotated[UploadFile, File(description="Resume as a PDF")],
    top_k: Annotated[int, Query(ge=1, le=50)] = 10,
    level: Annotated[str | None, Query(description="For example: Internship")] = None,
) -> MatchResponse:
    # A plain "def" runs in a worker thread, so slow matching does not block other requests.
    if file.content_type not in {"application/pdf", "application/x-pdf"}:
        raise HTTPException(status_code=415, detail="Please upload a PDF file.")

    pdf_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="The file is empty.")
    if len(pdf_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The file is larger than 5 MB.")

    try:
        return match_resume(pdf_bytes, top_k=top_k, level=level)
    except ResumeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:  # the index has not been built yet
        raise HTTPException(status_code=503, detail=str(exc)) from exc
