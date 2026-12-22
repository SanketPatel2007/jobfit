"""Ranking metrics and the simple baselines JobFit has to beat."""

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from jobfit.skills import tokenise


def dcg_at_k(grades, k: int) -> float:
    """Add up the grades, but count lower positions less."""
    top = np.asarray(grades, dtype=float)[:k]
    discounts = np.log2(np.arange(2, len(top) + 2))  # positions 1, 2, 3 -> log2 of 2, 3, 4
    return float(np.sum((2**top - 1) / discounts))


def ndcg_at_k(grades, k: int = 10) -> float:
    """DCG divided by the DCG of the perfect order. 1.0 means the order is perfect."""
    ideal = dcg_at_k(sorted(grades, reverse=True), k)
    return dcg_at_k(grades, k) / ideal if ideal > 0 else 0.0


def reciprocal_rank(grades, good: int = 2) -> float:
    """1 / position of the first good job. 0 when there is no good job."""
    for position, grade in enumerate(grades, start=1):
        if grade >= good:
            return 1 / position
    return 0.0


def bootstrap_ci(values, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    """95% confidence interval of the mean, found by resampling the resumes."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n_boot, len(values)), replace=True)
    low, high = np.percentile(samples.mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


# --- Baselines. Each returns one score per job, higher is better. ---


class TfidfBaseline:
    """Texts are similar when they share rare words."""

    def __init__(self, job_texts: list[str]):
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), min_df=2, max_features=100_000
        )
        self.job_matrix = self.vectorizer.fit_transform(job_texts)

    def score(self, resume_text: str) -> np.ndarray:
        # TF-IDF rows already have length 1, so the dot product is cosine similarity.
        return (self.job_matrix @ self.vectorizer.transform([resume_text]).T).toarray().ravel()


class Bm25Baseline:
    """The classic search-engine formula: like TF-IDF, with limits on repeats and length."""

    def __init__(self, job_texts: list[str]):
        self.bm25 = BM25Okapi([tokenise(t) for t in job_texts])

    def score(self, resume_text: str) -> np.ndarray:
        # Use each word once, because a resume is far longer than a normal search query.
        return self.bm25.get_scores(sorted(set(tokenise(resume_text))))


def jaccard(a: set, b: set) -> float:
    """Size of the overlap divided by the size of the union."""
    return len(a & b) / len(a | b) if a | b else 0.0
