import pytest
from conftest import RESUME_TEXT, make_pdf
from fastapi.testclient import TestClient

from app import api
from jobfit import pipeline

client = TestClient(api.app)


def upload(content: bytes, content_type: str = "application/pdf", **params):
    files = {"file": ("resume.pdf", content, content_type)}
    return client.post("/match", files=files, params=params)


@pytest.fixture
def fake_matcher(matcher, monkeypatch):
    monkeypatch.setattr(pipeline, "get_matcher", lambda: matcher)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_match_returns_ranked_jobs(fake_matcher):
    resp = upload(make_pdf(RESUME_TEXT), top_k=1, level="Internship")
    assert resp.status_code == 200
    assert [job["title"] for job in resp.json()["matches"]] == ["Data Scientist"]


def test_match_rejects_bad_uploads(monkeypatch):
    assert upload(b"hello", "text/plain").status_code == 415
    assert upload(b"").status_code == 400
    assert upload(b"%PDF-1.4").status_code == 422
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10)
    assert upload(b"x" * 11).status_code == 413


def test_match_explains_a_missing_index(monkeypatch):
    def no_index():
        raise FileNotFoundError("Run scripts/build_index.py first.")

    monkeypatch.setattr(pipeline, "get_matcher", no_index)
    resp = upload(make_pdf(RESUME_TEXT))
    assert resp.status_code == 503
    assert "build_index" in resp.json()["detail"]
