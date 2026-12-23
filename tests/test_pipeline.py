import numpy as np
import pytest
from conftest import RESUME_TEXT, FakeModel, make_pdf

from jobfit.embeddings import embed_texts, split_into_chunks
from jobfit.rerank import seniority_fit
from jobfit.resume import ResumeError, pdf_to_text
from jobfit.search import load_index, save_index


def test_long_texts_are_fully_embedded():
    text = "start " * 160 + "ending " * 160
    assert len(split_into_chunks(text)) == 2
    vectors = embed_texts([text, "start", "ending", ""], FakeModel())
    assert vectors.shape == (4, 256)
    assert np.linalg.norm(vectors[0]) == pytest.approx(1)
    assert vectors[0] @ vectors[2] > 0.5  # the last part was not cut off


def test_best_match_and_skill_gap(matcher):
    result = matcher.match_text(RESUME_TEXT, top_k=2, level="Internship")
    assert len(result.matches) == 2
    best = result.matches[0]
    assert best.title == "Data Scientist"
    assert best.matched_skills == ["Pandas", "Python", "SQL", "Statistics"]
    assert best.missing_skills == []
    assert best.location is None
    assert "It is listed at your experience level" in best.reasons

    other = result.matches[1]
    assert other.score <= best.score
    assert other.missing_skills


def test_index_survives_saving_and_loading(matcher, tmp_path):
    save_index(matcher.index, tmp_path)
    before = matcher.match_text(RESUME_TEXT)
    matcher.index = load_index(tmp_path)
    assert matcher.match_text(RESUME_TEXT) == before


def test_loading_a_missing_index_explains_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_index"):
        load_index(tmp_path)


def test_seniority_fit():
    assert seniority_fit("Internship", "Internship") == 1.0
    assert seniority_fit("Internship", "Executive") == 0.0
    assert seniority_fit(None, "Internship") == 0.5


def test_pdf_reading():
    assert "Pandas" in pdf_to_text(make_pdf(RESUME_TEXT))
    with pytest.raises(ResumeError, match="could not be read"):
        pdf_to_text(b"%PDF-1.4 broken")
    with pytest.raises(ResumeError, match="Almost no text"):
        pdf_to_text(make_pdf("Too short"))
