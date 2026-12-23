"""Project paths and settings in one place, so notebooks, scripts and the app agree."""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("JOBFIT_DATA_DIR", ROOT_DIR / "data"))

RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

LINKEDIN_DIR = RAW_DIR / "linkedin"
RESUMES_DIR = RAW_DIR / "resumes"
ESCO_DIR = RAW_DIR / "esco"

# Step 1 writes this file, step 2 reads it.
JOBS_CLEAN_PATH = PROCESSED_DIR / "jobs_clean.parquet"

# Step 2 writes this folder (vectors + skills), the app reads it.
INDEX_DIR = PROCESSED_DIR / "index"

# Hand labelling and evaluation.
LABEL_PAIRS_PATH = PROCESSED_DIR / "label_pairs.parquet"
LABELS_PATH = PROCESSED_DIR / "labels.csv"
RERANKER_PATH = PROCESSED_DIR / "reranker.joblib"
RESULTS_PATH = PROCESSED_DIR / "results.csv"

EMBED_MODEL = os.getenv("JOBFIT_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

RANDOM_SEED = 42
