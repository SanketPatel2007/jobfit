"""Grade resume-job pairs by hand, one at a time. Every click is saved at once.

Run: streamlit run app/label.py
"""

import pandas as pd
import streamlit as st

from jobfit.config import LABEL_PAIRS_PATH, LABELS_PATH

GRADES = {0: "0 Wrong field", 1: "1 Stretch", 2: "2 Could apply", 3: "3 Strong fit"}

st.set_page_config(page_title="JobFit labelling", layout="wide")

if not LABEL_PAIRS_PATH.exists():
    st.error("No pairs to grade yet. Run scripts/make_label_pairs.py first.")
    st.stop()

pairs = pd.read_parquet(LABEL_PAIRS_PATH)
if LABELS_PATH.exists():
    labels = pd.read_csv(LABELS_PATH, dtype={"resume_id": str, "job_id": str})
else:
    labels = pd.DataFrame(columns=["resume_id", "job_id", "grade"])

graded = set(zip(labels["resume_id"], labels["job_id"], strict=True))
keys = zip(pairs["resume_id"], pairs["job_id"], strict=True)
todo = pairs[[key not in graded for key in keys]]

st.progress(len(graded) / len(pairs), text=f"{len(graded)} of {len(pairs)} pairs graded")
if todo.empty:
    st.success("All pairs are graded. Now run scripts/evaluate.py.")
    st.stop()

pair = todo.iloc[0]
st.write("Would you call this person a fit for this job? Follow docs/labelling_guide.md.")

for column, (grade, text) in zip(st.columns(4), GRADES.items(), strict=True):
    if column.button(text, key=f"{pair.resume_id}-{pair.job_id}-{grade}"):
        row = pd.DataFrame([[pair.resume_id, pair.job_id, grade]], columns=labels.columns)
        row.to_csv(LABELS_PATH, mode="a", header=not LABELS_PATH.exists(), index=False)
        st.rerun()

left, right = st.columns(2)
left.subheader("Resume")
left.text(pair.resume_text)
right.subheader(pair.job_title)
right.text(pair.job_text)
