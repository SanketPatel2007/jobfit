"""The online flow: resume in, ranked jobs with reasons out."""

from functools import lru_cache

import numpy as np

from jobfit.config import ESCO_DIR, INDEX_DIR, RERANKER_PATH
from jobfit.embeddings import Encoder, embed_texts, load_model
from jobfit.rerank import load_reranker, make_features, score
from jobfit.resume import pdf_to_text
from jobfit.schemas import JobMatch, MatchResponse, MissingSkill
from jobfit.search import JobIndex, load_index, search
from jobfit.skills import build_vocab, extract_skills, learn_url

CANDIDATES = 100
MAX_MISSING_SHOWN = 8


class Matcher:
    """Holds the loaded index and models so that each request is fast."""

    def __init__(self, index: JobIndex, model: Encoder, vocab: dict, reranker=None):
        self.index = index
        self.model = model
        self.vocab = vocab
        self.reranker = reranker

    def match_text(self, text: str, top_k: int = 10, level: str | None = None) -> MatchResponse:
        # 1. Describe the resume in two ways: a set of skills and a vector.
        resume_skills = extract_skills(text, self.vocab)
        resume_vector = embed_texts([text], self.model)[0]

        # 2. Retrieve: quickly cut thousands of jobs down to 100.
        semantic, rows = search(self.index, resume_vector, CANDIDATES)
        jobs = self.index.jobs.iloc[rows].reset_index(drop=True)

        # 3. Re-rank: score those 100 more carefully and keep the best top_k.
        features = make_features(
            resume_vector, resume_skills, level, jobs, semantic, self.index.title_vectors[rows]
        )
        scores = score(features, self.reranker)
        best = np.argsort(-scores, kind="stable")[:top_k]

        return MatchResponse(
            resume_skills=sorted(resume_skills),
            matches=[
                self._explain(jobs.iloc[i], features.iloc[i], float(scores[i]), resume_skills)
                for i in best
            ],
        )

    @staticmethod
    def _explain(job, features, job_score: float, resume_skills: set[str]) -> JobMatch:
        wanted = set(job["skills"])
        matched = sorted(wanted & resume_skills)
        missing = sorted(wanted - resume_skills)

        reasons = [f"Text similarity to your resume: {features['semantic']:.2f} (0 to 1)"]
        if wanted:
            reasons.append(f"You have {len(matched)} of the {len(wanted)} skills we found in it")
        else:
            reasons.append("We found no skills from our list in this post")
        if features["seniority"] == 1.0:
            reasons.append("It is listed at your experience level")
        elif features["seniority"] < 0.5:
            reasons.append(f"Its level is different from yours: {_text(job, _LEVEL)}")

        return JobMatch(
            job_id=str(job["job_id"]),
            title=job["title"],
            company=_text(job, "company_name"),
            location=_text(job, "location"),
            url=_text(job, "job_posting_url"),
            score=min(max(job_score, 0.0), 1.0),
            reasons=reasons,
            matched_skills=matched,
            missing_skills=[
                MissingSkill(name=s, learn_url=learn_url(s)) for s in missing[:MAX_MISSING_SHOWN]
            ],
        )


_LEVEL = "formatted_experience_level"


def _text(job, column: str) -> str | None:
    """Missing cells come back from Pandas as NaN or None. Turn both into None."""
    value = job[column]
    return value if isinstance(value, str) and value else None


@lru_cache(maxsize=1)
def get_matcher() -> Matcher:
    """Load everything once, on the first request."""
    index = load_index(INDEX_DIR)
    # Always use the model the index was built with. Vectors of two models cannot be compared.
    return Matcher(
        index=index,
        model=load_model(index.model_name),
        vocab=build_vocab(ESCO_DIR if index.uses_esco else None),
        reranker=load_reranker(RERANKER_PATH),
    )


def match_resume(pdf_bytes: bytes, top_k: int = 10, level: str | None = None) -> MatchResponse:
    """Return the top_k jobs for one resume PDF."""
    text = pdf_to_text(pdf_bytes)  # first, so a bad file fails before the slow model loading
    return get_matcher().match_text(text, top_k=top_k, level=level)
