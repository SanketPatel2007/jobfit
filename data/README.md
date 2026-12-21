# data/

Everything in this folder except this file is git-ignored. **Never commit datasets**: the repo is
public, and the resume dataset has no licence that allows republishing.

Expected layout after you download (week 1):

```
data/
├── raw/
│   ├── linkedin/        # Kaggle: arshkon/linkedin-job-postings (unzipped as-is)
│   ├── resumes/         # Kaggle: snehaanbhawal/resume-dataset (research use only)
│   └── esco/            # ESCO skills CSV export (skills_en.csv, ...)
├── interim/             # intermediate outputs from notebooks
└── processed/           # cleaned, deduplicated tables the app reads
```

Download with the Kaggle CLI (put your `kaggle.json` token in `~/.kaggle/`, never in the repo):

```bash
kaggle datasets download -d arshkon/linkedin-job-postings -p data/raw/linkedin --unzip
kaggle datasets download -d snehaanbhawal/resume-dataset -p data/raw/resumes --unzip
```

ESCO: download the CSV package (English) from https://esco.ec.europa.eu/en/use-esco/download
and unzip it into `data/raw/esco/`.

Record the download date, file names and row counts in `docs/datasheet.md`.
