from fastapi.testclient import TestClient

from app.api import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_match_rejects_non_pdf():
    resp = client.post("/match", files={"file": ("resume.txt", b"hello", "text/plain")})
    assert resp.status_code == 415


def test_match_rejects_empty_file():
    resp = client.post("/match", files={"file": ("resume.pdf", b"", "application/pdf")})
    assert resp.status_code == 400


def test_match_not_implemented_yet():
    # Replace this test with real ones once jobfit.pipeline.match_resume works.
    resp = client.post("/match", files={"file": ("resume.pdf", b"%PDF-1.4", "application/pdf")})
    assert resp.status_code == 501
