"""Second stage: score each candidate job with a few easy-to-explain features."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from jobfit.skills import skill_coverage

FEATURES = ["semantic", "title", "coverage", "seniority"]

# Starting weights, chosen by hand. They are a guess until you train on your own labels.
HAND_WEIGHTS = {"semantic": 0.45, "title": 0.15, "coverage": 0.30, "seniority": 0.10}

GOOD_GRADE = 2  # labels of 2 or 3 count as a good match

LEVELS = {
    "Internship": 0,
    "Entry level": 1,
    "Associate": 2,
    "Mid-Senior level": 3,
    "Director": 4,
    "Executive": 5,
}


def seniority_fit(user_level: str | None, job_level: str | None) -> float:
    """1.0 for the same level, less for each step apart, 0.5 when either is unknown."""
    if user_level not in LEVELS or job_level not in LEVELS:
        return 0.5
    return max(0.0, 1.0 - abs(LEVELS[user_level] - LEVELS[job_level]) / 3)


def make_features(
    resume_vector: np.ndarray,
    resume_skills: set[str],
    user_level: str | None,
    jobs: pd.DataFrame,
    semantic: np.ndarray,
    title_vectors: np.ndarray,
) -> pd.DataFrame:
    """One row per candidate job. All inputs must be in the same job order."""
    return pd.DataFrame(
        {
            "semantic": np.clip(semantic, 0, 1),
            "title": np.clip(title_vectors @ resume_vector, 0, 1),
            "coverage": [skill_coverage(resume_skills, set(s)) for s in jobs["skills"]],
            "seniority": [
                seniority_fit(user_level, lvl) for lvl in jobs["formatted_experience_level"]
            ],
        },
        columns=FEATURES,
    )


def hand_weighted_score(features: pd.DataFrame) -> np.ndarray:
    """Weighted average of the features. The weights add up to 1, so the score is 0 to 1."""
    return sum(features[name].to_numpy() * weight for name, weight in HAND_WEIGHTS.items())


def train_reranker(features: pd.DataFrame, grades: np.ndarray):
    """Learn the weights from labels. Predicts the chance that a job is a good match."""
    is_good = np.asarray(grades) >= GOOD_GRADE
    if is_good.all() or not is_good.any():
        raise ValueError("Training needs both good (2-3) and bad (0-1) labels.")
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
    return model.fit(features[FEATURES], is_good)


def score(features: pd.DataFrame, reranker=None) -> np.ndarray:
    """Use the trained model if there is one, otherwise the hand-chosen weights."""
    if reranker is None:
        return hand_weighted_score(features)
    return reranker.predict_proba(features[FEATURES])[:, 1]


def load_reranker(path: Path):
    """Return the trained model, or None if you have not trained one yet."""
    return joblib.load(path) if Path(path).exists() else None
