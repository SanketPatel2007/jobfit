"""Offline step 1: raw posts -> clean, unique tech and data posts.

Run: python scripts/prepare_data.py --max-jobs 5000
"""

import argparse

from jobfit.config import JOBS_CLEAN_PATH, LINKEDIN_DIR, RANDOM_SEED
from jobfit.data import load_postings, prepare_jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-jobs", type=int, default=5000, help="0 keeps every job")
    parser.add_argument("--threshold", type=float, default=0.8, help="near-duplicate cut-off")
    args = parser.parse_args()

    jobs, counts = prepare_jobs(load_postings(LINKEDIN_DIR), args.threshold)
    if args.max_jobs and len(jobs) > args.max_jobs:
        jobs = jobs.sample(args.max_jobs, random_state=RANDOM_SEED).reset_index(drop=True)
    counts["Saved"] = len(jobs)

    JOBS_CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    jobs.to_parquet(JOBS_CLEAN_PATH, index=False)

    print("Copy this table into docs/datasheet.md:\n")
    for step, rows in counts.items():
        print(f"| {step} | {rows:,} |")
    print(f"\nSaved to {JOBS_CLEAN_PATH}")


if __name__ == "__main__":
    main()
