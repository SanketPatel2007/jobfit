"""Streamlit frontend. Placeholder: uploads a PDF to the API and renders the result."""

import os

import requests
import streamlit as st

API_URL = os.getenv("JOBFIT_API_URL", "http://localhost:8000")

st.set_page_config(page_title="JobFit", page_icon="🧭", layout="wide")
st.title("JobFit")
st.caption(
    "Upload your resume to see matching tech and data jobs, why they match, and which "
    "skills you are missing. Your resume is processed in memory and never stored."
)

uploaded = st.file_uploader("Resume (PDF)", type=["pdf"])
top_k = st.slider("How many jobs to show", min_value=5, max_value=25, value=10)

if uploaded and st.button("Find jobs", type="primary"):
    with st.spinner("Matching..."):
        try:
            resp = requests.post(
                f"{API_URL}/match",
                files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                params={"top_k": top_k},
                timeout=60,
            )
        except requests.RequestException as exc:
            st.error(f"Could not reach the API at {API_URL}: {exc}")
            st.stop()

    if resp.status_code == 501:
        st.info("The matching pipeline is not built yet. Coming soon.")
        st.stop()
    if not resp.ok:
        st.error(f"API error {resp.status_code}: {resp.text}")
        st.stop()

    data = resp.json()
    if data.get("resume_skills"):
        st.subheader("Skills found in your resume")
        st.write(", ".join(data["resume_skills"]))

    st.subheader("Top matches")
    for i, job in enumerate(data.get("matches", []), start=1):
        company = f" · {job['company']}" if job.get("company") else ""
        with st.expander(f"{i}. {job['title']}{company} · {job['score']:.0%} match"):
            for reason in job.get("reasons", []):
                st.markdown(f"- {reason}")
            missing = job.get("missing_skills", [])
            if missing:
                st.markdown("**Skills to learn**")
                for skill in missing:
                    url = skill.get("learn_url")
                    st.markdown(f"- [{skill['name']}]({url})" if url else f"- {skill['name']}")
