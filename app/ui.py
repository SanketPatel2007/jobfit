"""Streamlit page: upload a resume, see matching jobs and missing skills.

It calls the matching code directly. If JOBFIT_API_URL is set, it calls the API instead.
"""

import os

import requests
import streamlit as st

from jobfit.pipeline import match_resume
from jobfit.rerank import LEVELS
from jobfit.resume import ResumeError
from jobfit.schemas import MatchResponse

API_URL = os.getenv("JOBFIT_API_URL")
NOT_SURE = "Not sure"


def find_matches(pdf_bytes: bytes, top_k: int, level: str | None) -> MatchResponse:
    """Get matches from the API if there is one, otherwise from the library."""
    if not API_URL:
        return match_resume(pdf_bytes, top_k=top_k, level=level)
    resp = requests.post(
        f"{API_URL}/match",
        files={"file": ("resume.pdf", pdf_bytes, "application/pdf")},
        params={"top_k": top_k, "level": level},
        timeout=120,
    )
    if resp.status_code == 422:
        raise ResumeError(resp.json()["detail"])
    resp.raise_for_status()
    return MatchResponse.model_validate(resp.json())


st.set_page_config(page_title="JobFit", page_icon="🧭", layout="centered")
st.title("JobFit")
st.caption(
    "Upload your resume to see matching tech and data jobs, why they match, and which "
    "skills you are missing. JobFit does not save your resume."
)

uploaded = st.file_uploader("Resume (PDF, up to 5 MB)", type=["pdf"])
level = st.selectbox("Your experience level", [NOT_SURE, *LEVELS])
top_k = st.slider("How many jobs to show", min_value=5, max_value=25, value=10)

if not (uploaded and st.button("Find jobs", type="primary")):
    st.stop()

try:
    with st.spinner("Matching. The first run loads the model and takes longer."):
        result = find_matches(uploaded.getvalue(), top_k, None if level == NOT_SURE else level)
except (ResumeError, FileNotFoundError) as exc:
    st.error(str(exc))
    st.stop()
except requests.RequestException as exc:
    st.error(f"The matching service did not answer correctly: {exc}")
    st.stop()

st.subheader("Skills found in your resume")
st.write(", ".join(result.resume_skills) or "None from our list.")

st.subheader("Top matches")
st.caption("The score only orders the jobs. It is not your chance of getting hired.")
for position, job in enumerate(result.matches, start=1):
    place = " · ".join(part for part in (job.company, job.location) if part)
    with st.expander(f"{position}. {job.title} (score {job.score:.2f})", expanded=position == 1):
        if place:
            st.write(place)
        for reason in job.reasons:
            st.markdown(f"- {reason}")
        if job.matched_skills:
            st.markdown("**You have:** " + ", ".join(job.matched_skills))
        if job.missing_skills:
            links = [f"[{skill.name}]({skill.learn_url})" for skill in job.missing_skills]
            st.markdown("**To learn:** " + ", ".join(links))
        if job.url:
            st.link_button("Open the job post", job.url)
