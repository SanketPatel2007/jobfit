"""Project paths and settings in one place, so notebooks and the app agree."""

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

# Output of week 1 (notebooks/01_load_and_dedup.ipynb).
JOBS_CLEAN_PATH = PROCESSED_DIR / "jobs_clean.parquet"

RANDOM_SEED = 42
