"""Evaluation step 1: choose the resume-job pairs that you will grade by hand.

For each resume, take the top jobs of several methods plus a few random ones. If we only
graded JobFit's own results, the other methods could never look good (pooling bias).

Run: python scripts/make_label_pairs.py --resumes 50 --per-resume 20
"""

import argparse

import numpy as np
import pandas as pd

from jobfit.config import LABEL_PAIRS_PATH, LABELS_PATH, RANDOM_SEED, RESUMES_DIR
from jobfit.embeddings import embed_texts
from jobfit.evaluate import Bm25Baseline, TfidfBaseline
from jobfit.pipeline import get_matcher
from jobfit.search import search

POOL_PER_METHOD = 30


def load_resumes(categories: list[str]) -> pd.DataFrame:
    """Read Resume.csv from the Kaggle download and keep the chosen categories."""
    found = sorted(RESUMES_DIR.rglob("Resume.csv"))
    if not found:
        raise SystemExit(f"No Resume.csv under {RESUMES_DIR}. See data/README.md.")
    df = pd.read_csv(found[0], dtype={"ID": str}).dropna(subset=["Resume_str"])
    return df[df["Category"].isin(categories)].drop_duplicates("ID").drop_duplicates("Resume_str")


def take_turns(rankings: list[list[int]], random_rows: list[int], size: int) -> list[int]:
    """Pick jobs from each ranking in turn, then add random jobs until size is reached."""
    chosen: list[int] = []
    from_methods = size - size // 5  # one fifth of the pool is random
    for same_position in zip(*rankings, strict=True):
        for row in same_position:
            if row not in chosen and len(chosen) < from_methods:
                chosen.append(row)
    for row in random_rows:
        if row not in chosen and len(chosen) < size:
            chosen.append(row)
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resumes", type=int, default=50)
    parser.add_argument("--per-resume", type=int, default=20)
    parser.add_argument("--categories", nargs="+", default=["INFORMATION-TECHNOLOGY"])
    args = parser.parse_args()
    if LABELS_PATH.exists():
        raise SystemExit(f"{LABELS_PATH} exists. Move it away first so no grades are lost.")

    resumes = load_resumes(args.categories)
    resumes = resumes.sample(min(args.resumes, len(resumes)), random_state=RANDOM_SEED)

    matcher = get_matcher()
    jobs = matcher.index.jobs
    texts = (jobs["title"] + ". " + jobs["description"]).tolist()
    baselines = [TfidfBaseline(texts), Bm25Baseline(texts)]
    rng = np.random.default_rng(RANDOM_SEED)

    pairs = []
    for resume in resumes.itertuples():
        vector = embed_texts([resume.Resume_str], matcher.model)[0]
        rankings = [search(matcher.index, vector, POOL_PER_METHOD)[1].tolist()]
        for baseline in baselines:
            order = np.argsort(-baseline.score(resume.Resume_str), kind="stable")
            rankings.append(order[:POOL_PER_METHOD].tolist())

        pool = take_turns(rankings, rng.permutation(len(jobs)).tolist(), args.per_resume)
        rng.shuffle(pool)  # hide which method found which job
        for row in pool:
            job = jobs.iloc[row]
            pairs.append(
                {
                    "resume_id": resume.ID,
                    "job_id": job["job_id"],
                    "resume_text": resume.Resume_str,
                    "job_title": job["title"],
                    "job_text": job["description"],
                }
            )

    pd.DataFrame(pairs).to_parquet(LABEL_PAIRS_PATH, index=False)
    print(f"Saved {len(pairs)} pairs from {len(resumes)} resumes to {LABEL_PAIRS_PATH}")
    print("Now grade them: streamlit run app/label.py")


if __name__ == "__main__":
    main()
