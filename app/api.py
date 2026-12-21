"""FastAPI backend. Placeholder: wires the routes, the ML lives in jobfit.pipeline."""

from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from jobfit import __version__
from jobfit.pipeline import match_resume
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
async def match(
    file: Annotated[UploadFile, File(description="Resume as a PDF")],
    top_k: Annotated[int, Query(ge=1, le=50)] = 10,
) -> MatchResponse:
    if file.content_type not in {"application/pdf", "application/x-pdf"}:
        raise HTTPException(status_code=415, detail="Please upload a PDF file.")

    pdf_bytes = await file.read()  # kept in memory only, never written to disk
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="The file is empty.")
    if len(pdf_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The file is larger than 5 MB.")

    try:
        return match_resume(pdf_bytes, top_k=top_k)
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
