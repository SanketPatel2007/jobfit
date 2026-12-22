"""Evaluation step 2: compare JobFit with the baselines on your hand-graded pairs.

Run: python scripts/evaluate.py
Every method ranks the same graded jobs of each resume. The trained re-ranker is tested only
on resumes it was not trained on.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from jobfit.config import LABEL_PAIRS_PATH, LABELS_PATH, RERANKER_PATH, RESULTS_PATH
from jobfit.embeddings import embed_texts
from jobfit.evaluate import (
    Bm25Baseline,
    TfidfBaseline,
    bootstrap_ci,
    jaccard,
    ndcg_at_k,
    reciprocal_rank,
)
from jobfit.pipeline import get_matcher
from jobfit.rerank import hand_weighted_score, make_features, score, train_reranker
from jobfit.skills import extract_skills

MIN_RESUMES_TO_TRAIN = 10


def score_pairs(pairs: pd.DataFrame, matcher) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (scores of every method, re-ranker features), one row per pair."""
    jobs = matcher.index.jobs
    row_of_job = {job_id: row for row, job_id in enumerate(jobs["job_id"])}
    texts = (jobs["title"] + ". " + jobs["description"]).tolist()
    tfidf, bm25 = TfidfBaseline(texts), Bm25Baseline(texts)

    all_scores, all_features = [], []
    for _, group in pairs.groupby("resume_id", sort=False):
        text = group["resume_text"].iloc[0]
        rows = [row_of_job[job_id] for job_id in group["job_id"]]
        skills = extract_skills(text, matcher.vocab)
        vector = embed_texts([text], matcher.model)[0]
        job_vectors = np.vstack([matcher.index.vectors.reconstruct(row) for row in rows])

        features = make_features(
            vector,
            skills,
            None,
            jobs.iloc[rows],
            job_vectors @ vector,
            matcher.index.title_vectors[rows],
        )
        all_features.append(features.set_index(group.index))
        all_scores.append(
            pd.DataFrame(
                {
                    "Skill overlap (Jaccard)": [
                        jaccard(skills, set(s)) for s in jobs["skills"].iloc[rows]
                    ],
                    "TF-IDF + cosine": tfidf.score(text)[rows],
                    "BM25": bm25.score(text)[rows],
                    "Embeddings only": features["semantic"].to_numpy(),
                    "JobFit, hand-chosen weights": hand_weighted_score(features),
                },
                index=group.index,
            )
        )
    return pd.concat(all_scores), pd.concat(all_features)


def cross_validated_scores(features: pd.DataFrame, pairs: pd.DataFrame) -> np.ndarray:
    """Score each resume with a model trained only on the other resumes."""
    result = np.zeros(len(pairs))
    folds = GroupKFold(n_splits=5)
    for train, test in folds.split(features, pairs["grade"], groups=pairs["resume_id"]):
        model = train_reranker(features.iloc[train], pairs["grade"].iloc[train])
        result[test] = score(features.iloc[test], model)
    return result


def summarise(pairs: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Average nDCG@10 and MRR over resumes, with a 95% interval for nDCG."""
    # A resume with no good job at all cannot tell a good ranking from a bad one.
    best_grade = pairs.groupby("resume_id")["grade"].transform("max")
    usable = pairs[best_grade >= 2]

    table = []
    for method in scores.columns:
        ndcgs, ranks = [], []
        for _, group in usable.groupby("resume_id"):
            order = scores.loc[group.index, method].sort_values(ascending=False, kind="stable")
            grades = group["grade"].loc[order.index].tolist()
            ndcgs.append(ndcg_at_k(grades, 10))
            ranks.append(reciprocal_rank(grades))
        low, high = bootstrap_ci(ndcgs)
        table.append(
            {
                "Method": method,
                "nDCG@10": round(float(np.mean(ndcgs)), 3),
                "95% CI": f"{low:.3f} to {high:.3f}",
                "MRR": round(float(np.mean(ranks)), 3),
                "Resumes": len(ndcgs),
            }
        )
    return pd.DataFrame(table)


def main() -> None:
    if not LABELS_PATH.exists():
        raise SystemExit("No grades yet. Run scripts/make_label_pairs.py, then app/label.py.")
    text_ids = {"resume_id": str, "job_id": str}
    labels = pd.read_csv(LABELS_PATH, dtype=text_ids)
    pairs = pd.read_parquet(LABEL_PAIRS_PATH).merge(labels, on=["resume_id", "job_id"])
    if pairs.groupby("resume_id")["grade"].max().lt(2).all():
        raise SystemExit("No resume has a job graded 2 or 3 yet, so there is nothing to rank.")

    scores, features = score_pairs(pairs, get_matcher())
    if pairs["resume_id"].nunique() >= MIN_RESUMES_TO_TRAIN:
        scores["JobFit, trained re-ranker"] = cross_validated_scores(features, pairs)
        # The app uses a model trained on all grades. Its honest score is the one above.
        joblib.dump(train_reranker(features, pairs["grade"]), RERANKER_PATH)
        print(f"Saved the trained re-ranker to {RERANKER_PATH}\n")
    else:
        print(f"Grade at least {MIN_RESUMES_TO_TRAIN} resumes to train the re-ranker.\n")

    results = summarise(pairs, scores)
    results.to_csv(RESULTS_PATH, index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
