"""Shared test helpers. No downloads: the fake model below replaces the real one."""

import io

import numpy as np
import pandas as pd
import pytest
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate
from sklearn.feature_extraction.text import HashingVectorizer

from jobfit.pipeline import Matcher
from jobfit.search import build_index
from jobfit.skills import build_vocab

RESUME_TEXT = (
    "Student looking for a data scientist internship. I built machine learning projects with "
    "Python, Pandas and scikit-learn, cleaned data with SQL and presented my results to my "
    "class. Education: B.Tech in computer science, third year. I enjoy statistics and learning."
)


class FakeModel:
    """Counts words into 256 buckets. Texts that share words get similar vectors."""

    def encode(self, sentences, **kwargs):
        vectorizer = HashingVectorizer(n_features=256, alternate_sign=False)
        return vectorizer.transform(sentences).toarray().astype(np.float32)


def make_pdf(text: str) -> bytes:
    buffer = io.BytesIO()
    style = getSampleStyleSheet()["Normal"]
    SimpleDocTemplate(buffer).build([Paragraph(text, style)])
    return buffer.getvalue()


@pytest.fixture
def jobs() -> pd.DataFrame:
    rows = [
        ["1", "Data Scientist", "Python, Pandas, SQL and statistics projects.", "Internship"],
        ["2", "Frontend Developer", "React, CSS and JavaScript user interfaces.", "Entry level"],
        ["3", "DevOps Engineer", "Kubernetes, Terraform and Linux servers.", None],
    ]
    columns = ["job_id", "title", "description", "formatted_experience_level"]
    df = pd.DataFrame(rows, columns=columns)
    return df.assign(company_name="Example", location=None, job_posting_url=None)


@pytest.fixture
def matcher(jobs) -> Matcher:
    vocab = build_vocab()
    return Matcher(build_index(jobs, FakeModel(), "fake", vocab), FakeModel(), vocab)
