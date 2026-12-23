"""Offline step 2: clean posts -> skills, vectors and a FAISS index.

Run: python scripts/build_index.py          (add --esco to use the ESCO skill list too)
"""

import argparse

import pandas as pd

from jobfit.config import EMBED_MODEL, ESCO_DIR, INDEX_DIR, JOBS_CLEAN_PATH
from jobfit.embeddings import load_model
from jobfit.search import build_index, save_index
from jobfit.skills import build_vocab


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--esco", action="store_true", help="also use the ESCO skill list")
    args = parser.parse_args()

    if not JOBS_CLEAN_PATH.exists():
        raise SystemExit("Run scripts/prepare_data.py first.")
    jobs = pd.read_parquet(JOBS_CLEAN_PATH)

    vocab = build_vocab(ESCO_DIR if args.esco else None)
    index = build_index(jobs, load_model(), EMBED_MODEL, vocab, uses_esco=args.esco)
    save_index(index, INDEX_DIR)

    no_skills = (index.jobs["skills"].str.len() == 0).mean()
    print(f"Indexed {len(jobs):,} jobs in {INDEX_DIR}")
    print(f"Jobs where no skill was found: {no_skills:.1%}")


if __name__ == "__main__":
    main()
